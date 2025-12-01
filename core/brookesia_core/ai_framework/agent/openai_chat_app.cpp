/*
 * SPDX-FileCopyrightText: 2025 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <mutex>
#include <string>
#include "esp_timer.h"
#include "esp_err.h"
#include "esp_check.h"
#include "esp_gmf_oal_sys.h"
#include "esp_gmf_oal_thread.h"
#include "esp_gmf_oal_mem.h"
#include "esp_http_client.h"
#include "cJSON.h"
#include "boost/thread.hpp"
#include "private/esp_brookesia_ai_agent_utils.hpp"
#include "audio_processor.h"
#include "openai_chat_app.hpp"

#define SPEAKING_TIMEOUT_MS         (2000)
#define SPEAKING_MUTE_DELAY_MS      (2000)
#define AUDIO_RECORDER_READ_SIZE    (1024)

struct openai_chat_t {
    std::recursive_mutex    chat_mutex;
    bool                    chat_start;
    bool                    chat_pause;
    bool                    chat_sleep;
    bool                    speaking;
    bool                    wakeup;
    bool                    wakeup_start;
    bool                    websocket_connected;
    esp_timer_handle_t      speaking_timeout_timer;
    esp_gmf_oal_thread_t    read_thread;
    OpenAIChatAgentInfo     agent_info;
    OpenAIChatRobotInfo     robot_info;
};

static struct openai_chat_t openai_chat = {};
static const char *openai_base_url = "https://api.openai.com/v1";

boost::signals2::signal<void(const std::string &emoji)> openai_chat_emoji_signal;
boost::signals2::signal<void(bool is_speaking)> openai_chat_speaking_signal;
boost::signals2::signal<void(void)> openai_chat_response_signal;
boost::signals2::signal<void(bool is_wake_up)> openai_chat_wake_up_signal;
boost::signals2::signal<void(void)> openai_chat_websocket_disconnected_signal;
boost::signals2::signal<void(int code)> openai_chat_error_signal;

void OpenAIChatAgentInfo::dump() const
{
    ESP_UTILS_LOGI(
        "\n{OpenAIChatInfo}:\n"
        "\t-api_key: %s\n"
        "\t-model: %s\n"
        "\t-voice_model: %s\n"
        "\t-voice_name: %s\n"
        "\t-system_prompt: %s\n"
        "\t-base_url: %s\n",
        api_key.c_str(), model.c_str(), voice_model.c_str(), voice_name.c_str(),
        system_prompt.c_str(), base_url.c_str()
    );
}

bool OpenAIChatAgentInfo::isValid() const
{
    return !api_key.empty() && !model.empty();
}

void OpenAIChatRobotInfo::dump() const
{
    ESP_UTILS_LOGI(
        "\n{OpenAIRobotInfo}:\n"
        "\t-name: %s\n"
        "\t-description: %s\n",
        name.c_str(), description.c_str()
    );
}

bool OpenAIChatRobotInfo::isValid() const
{
    return !name.empty();
}

static void change_speaking_state(bool is_speaking, bool force = false)
{
    ESP_UTILS_LOG_TRACE_GUARD();

    if ((is_speaking == openai_chat.speaking) && !force) {
        if (is_speaking) {
            esp_timer_restart(openai_chat.speaking_timeout_timer, SPEAKING_TIMEOUT_MS * 1000);
        }
        return;
    }

    ESP_UTILS_LOGI("change_speaking_state: %d, force: %d", is_speaking, force);

    if (is_speaking) {
        if (esp_gmf_afe_keep_awake(audio_processor_get_afe_handle(), true) != ESP_OK) {
            ESP_UTILS_LOGE("Keep awake failed");
        }
        if (!esp_timer_is_active(openai_chat.speaking_timeout_timer)) {
            esp_timer_start_once(openai_chat.speaking_timeout_timer, SPEAKING_TIMEOUT_MS * 1000);
        }
    } else {
        if (esp_gmf_afe_keep_awake(audio_processor_get_afe_handle(), false) != ESP_OK) {
            ESP_UTILS_LOGE("Keep awake failed");
        }
        if (esp_timer_is_active(openai_chat.speaking_timeout_timer)) {
            esp_timer_stop(openai_chat.speaking_timeout_timer);
        }
    }
    openai_chat.speaking = is_speaking;
    openai_chat_speaking_signal(is_speaking);
}

static void change_wakeup_state(bool is_wakeup, bool force = false)
{
    ESP_UTILS_LOG_TRACE_GUARD();

    if ((is_wakeup == openai_chat.wakeup) && !force) {
        return;
    }

    ESP_UTILS_LOGI("change_wakeup_state: %d, force: %d", is_wakeup, force);
    openai_chat.wakeup = is_wakeup;
    openai_chat_wake_up_signal(is_wakeup);
}

// TODO: Implement OpenAI API integration
// This is a placeholder implementation that needs to be completed
// You need to implement:
// 1. Speech-to-text using OpenAI Whisper API (/v1/audio/transcriptions)
// 2. Chat completion using OpenAI Chat API (/v1/chat/completions)
// 3. Text-to-speech using OpenAI TTS API (/v1/audio/speech)
// 4. Audio format conversion (G711A to WAV/MP3 for Whisper)
// 5. Audio playback for TTS responses

static void recorder_event_callback_fn(void *event, void *ctx)
{
    if (!openai_chat.chat_start || openai_chat.chat_pause) {
        ESP_UTILS_LOGD("chat is not started or paused, skip AFE event");
        return;
    }

    esp_gmf_afe_evt_t *afe_evt = (esp_gmf_afe_evt_t *)event;
    switch (afe_evt->type) {
    case ESP_GMF_AFE_EVT_WAKEUP_START: {
        ESP_UTILS_LOGI("wakeup start");
        change_speaking_state(false);
        change_wakeup_state(true);
        openai_chat.wakeup_start = true;
        openai_chat_response_signal();
        break;
    }
    case ESP_GMF_AFE_EVT_WAKEUP_END:
        ESP_UTILS_LOGI("wakeup end");
        change_speaking_state(false);
        change_wakeup_state(false);
        // TODO: Send audio to Whisper API for transcription
        break;
    case ESP_GMF_AFE_EVT_VAD_START:
        ESP_UTILS_LOGI("vad start");
        break;
    case ESP_GMF_AFE_EVT_VAD_END:
        ESP_UTILS_LOGI("vad end");
        // TODO: Send audio to Whisper API for transcription
        break;
    default:
        break;
    }
}

static void audio_data_read_task(void *pv)
{
    openai_chat_t *chat = (openai_chat_t *)pv;

    uint8_t *data = (uint8_t *)esp_gmf_oal_calloc(1, AUDIO_RECORDER_READ_SIZE);
    int ret = 0;
    while (true) {
        ret = audio_recorder_read_data(data, AUDIO_RECORDER_READ_SIZE);
        if (chat->chat_start && chat->wakeup && !chat->chat_pause && !chat->chat_sleep && !chat->speaking) {
            // TODO: Buffer audio data for sending to Whisper API
            // Need to convert G711A to WAV/MP3 format
        }
    }
}

static void audio_pipe_open(void)
{
    vTaskDelay(pdMS_TO_TICKS(800));
    audio_recorder_open(recorder_event_callback_fn, NULL);
    audio_playback_open();
    audio_playback_run();
}

esp_err_t openai_chat_app_init(void)
{
    ESP_UTILS_LOG_TRACE_GUARD();

    esp_timer_create_args_t timer_args = {
        .callback = [](void *arg)
        {
            ESP_UTILS_LOGI("speaking timeout start");
            boost::thread([&]() {
                change_speaking_state(false);
            }).detach();
            ESP_UTILS_LOGI("speaking timeout end");
        },
        .arg = &openai_chat,
        .dispatch_method = ESP_TIMER_TASK,
        .name = "speaking_timeout",
        .skip_unhandled_events = false
    };
    esp_timer_create(&timer_args, &openai_chat.speaking_timeout_timer);

    audio_pipe_open();

    esp_gmf_oal_thread_create(
        &openai_chat.read_thread, "audio_data_read", audio_data_read_task, (void *)&openai_chat, 3096, 12, true, 1
    );

    return ESP_OK;
}

esp_err_t openai_chat_app_start(const OpenAIChatAgentInfo &agent_info, const OpenAIChatRobotInfo &robot_info)
{
    ESP_UTILS_LOG_TRACE_GUARD();

    std::lock_guard lock(openai_chat.chat_mutex);

    openai_chat.agent_info = agent_info;
    openai_chat.robot_info = robot_info;

    if (openai_chat.agent_info.base_url.empty()) {
        openai_chat.agent_info.base_url = openai_base_url;
    }

    if (openai_chat.agent_info.voice_model.empty()) {
        openai_chat.agent_info.voice_model = "tts-1";
    }

    if (openai_chat.agent_info.voice_name.empty()) {
        openai_chat.agent_info.voice_name = "alloy";
    }

    if (openai_chat.agent_info.model.empty()) {
        openai_chat.agent_info.model = "gpt-3.5-turbo";
    }

    openai_chat.chat_start = true;
    openai_chat.websocket_connected = true; // OpenAI uses REST, so we consider it "connected"

    ESP_UTILS_LOGI("OpenAI chat started");
    return ESP_OK;
}

esp_err_t openai_chat_app_stop(void)
{
    ESP_UTILS_LOG_TRACE_GUARD();

    std::lock_guard lock(openai_chat.chat_mutex);

    openai_chat.chat_start = false;
    openai_chat.websocket_connected = false;

    ESP_UTILS_LOGI("OpenAI chat stopped");
    return ESP_OK;
}

void openai_chat_app_resume(void)
{
    ESP_UTILS_LOG_TRACE_GUARD();

    std::lock_guard lock(openai_chat.chat_mutex);
    openai_chat.chat_pause = false;
}

void openai_chat_app_pause(void)
{
    ESP_UTILS_LOG_TRACE_GUARD();

    std::lock_guard lock(openai_chat.chat_mutex);
    openai_chat.chat_pause = true;
}

void openai_chat_app_wakeup(void)
{
    ESP_UTILS_LOG_TRACE_GUARD();

    std::lock_guard lock(openai_chat.chat_mutex);
    openai_chat.chat_sleep = false;
}

void openai_chat_app_sleep(void)
{
    ESP_UTILS_LOG_TRACE_GUARD();

    std::lock_guard lock(openai_chat.chat_mutex);
    openai_chat.chat_sleep = true;
}

void openai_chat_app_interrupt(void)
{
    ESP_UTILS_LOG_TRACE_GUARD();

    std::lock_guard lock(openai_chat.chat_mutex);
    // TODO: Implement interrupt logic for OpenAI
    change_speaking_state(false);
}

