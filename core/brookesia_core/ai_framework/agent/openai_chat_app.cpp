/*
 * SPDX-FileCopyrightText: 2025 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <mutex>
#include <string>
#include <vector>
#include <memory>
#include <new>
#include <cstdio>
#include <cerrno>
#include <cstring>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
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
    // Audio buffer for OpenAI API
    std::vector<uint8_t>    audio_buffer;
    bool                    recording_audio;
};

static struct openai_chat_t openai_chat = {};
static const char *openai_base_url = "https://api.openai.com/v1";

constexpr uint32_t OPENAI_PROCESS_TASK_STACK = 10 * 1024;
constexpr UBaseType_t OPENAI_PROCESS_TASK_PRIO = 5;

struct OpenAIProcessContext {
    std::vector<uint8_t> audio_data;
};

// Initialize audio buffer
static void init_audio_buffer(void)
{
    std::lock_guard<std::recursive_mutex> lock(openai_chat.chat_mutex);
    openai_chat.audio_buffer.clear();
    openai_chat.recording_audio = false;
}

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

// OpenAI API helper functions
static std::string openai_whisper_transcribe(const std::vector<uint8_t> &audio_data);
static std::string openai_chat_completion(const std::string &user_text);
static std::vector<uint8_t> openai_tts_generate(const std::string &text);
static std::vector<uint8_t> convert_g711a_to_wav(const std::vector<uint8_t> &g711a_data);
static void openai_process_audio_task(void *ctx);
static bool schedule_openai_processing(const std::vector<uint8_t> &audio_data);

// HTTP event handler for OpenAI API requests
static esp_err_t http_event_handler(esp_http_client_event_t *evt)
{
    switch (evt->event_id) {
    case HTTP_EVENT_ERROR:
        ESP_UTILS_LOGD("HTTP_EVENT_ERROR");
        break;
    case HTTP_EVENT_ON_CONNECTED:
        ESP_UTILS_LOGD("HTTP_EVENT_ON_CONNECTED");
        break;
    case HTTP_EVENT_HEADER_SENT:
        ESP_UTILS_LOGD("HTTP_EVENT_HEADER_SENT");
        break;
    case HTTP_EVENT_ON_HEADER:
        ESP_UTILS_LOGD("HTTP_EVENT_ON_HEADER, key=%s, value=%s", evt->header_key, evt->header_value);
        break;
    case HTTP_EVENT_ON_DATA:
        ESP_UTILS_LOGD("HTTP_EVENT_ON_DATA, len=%d, chunked=%d", evt->data_len, esp_http_client_is_chunked_response(evt->client));
        // Store response data (handle both chunked and non-chunked)
        if (evt->user_data) {
            std::vector<uint8_t> *response = (std::vector<uint8_t> *)evt->user_data;
            response->insert(response->end(), (uint8_t *)evt->data, (uint8_t *)evt->data + evt->data_len);
            ESP_UTILS_LOGD("Response buffer size now: %zu", response->size());
        }
        break;
    case HTTP_EVENT_ON_FINISH:
        ESP_UTILS_LOGD("HTTP_EVENT_ON_FINISH");
        break;
    case HTTP_EVENT_DISCONNECTED:
        ESP_UTILS_LOGI("HTTP_EVENT_DISCONNECTED");
        break;
    default:
        break;
    }
    return ESP_OK;
}

// Simple A-law decoder (G711A to PCM)
static int16_t alaw_to_linear(uint8_t alaw)
{
    alaw ^= 0x55;
    int sign = alaw & 0x80;
    int exponent = (alaw & 0x70) >> 4;
    int mantissa = alaw & 0x0F;
    
    int linear = mantissa << (exponent + 3);
    if (exponent != 0) {
        linear += (1 << (exponent + 2));
    }
    if (sign) {
        linear = -linear;
    }
    return (int16_t)linear;
}

// Convert G711A (A-law, 8kHz) to WAV format (PCM, 8kHz, 16-bit, mono)
static std::vector<uint8_t> convert_g711a_to_wav(const std::vector<uint8_t> &g711a_data)
{
    // Decode A-law to PCM
    std::vector<int16_t> pcm_data;
    pcm_data.reserve(g711a_data.size());
    for (uint8_t sample : g711a_data) {
        pcm_data.push_back(alaw_to_linear(sample));
    }
    
    std::vector<uint8_t> wav_data;
    
    // WAV header (44 bytes)
    uint32_t data_size = pcm_data.size() * sizeof(int16_t);
    uint32_t file_size = 36 + data_size;
    uint32_t sample_rate = 8000;
    uint16_t channels = 1;
    uint16_t bits_per_sample = 16;
    uint32_t byte_rate = sample_rate * channels * bits_per_sample / 8;
    uint16_t block_align = channels * bits_per_sample / 8;
    
    // RIFF header
    wav_data.push_back('R'); wav_data.push_back('I'); wav_data.push_back('F'); wav_data.push_back('F');
    wav_data.insert(wav_data.end(), (uint8_t *)&file_size, (uint8_t *)&file_size + 4);
    wav_data.push_back('W'); wav_data.push_back('A'); wav_data.push_back('V'); wav_data.push_back('E');
    
    // fmt chunk
    wav_data.push_back('f'); wav_data.push_back('m'); wav_data.push_back('t'); wav_data.push_back(' ');
    uint32_t fmt_size = 16;
    wav_data.insert(wav_data.end(), (uint8_t *)&fmt_size, (uint8_t *)&fmt_size + 4);
    uint16_t audio_format = 1; // PCM
    wav_data.insert(wav_data.end(), (uint8_t *)&audio_format, (uint8_t *)&audio_format + 2);
    wav_data.insert(wav_data.end(), (uint8_t *)&channels, (uint8_t *)&channels + 2);
    wav_data.insert(wav_data.end(), (uint8_t *)&sample_rate, (uint8_t *)&sample_rate + 4);
    wav_data.insert(wav_data.end(), (uint8_t *)&byte_rate, (uint8_t *)&byte_rate + 4);
    wav_data.insert(wav_data.end(), (uint8_t *)&block_align, (uint8_t *)&block_align + 2);
    wav_data.insert(wav_data.end(), (uint8_t *)&bits_per_sample, (uint8_t *)&bits_per_sample + 2);
    
    // data chunk
    wav_data.push_back('d'); wav_data.push_back('a'); wav_data.push_back('t'); wav_data.push_back('a');
    wav_data.insert(wav_data.end(), (uint8_t *)&data_size, (uint8_t *)&data_size + 4);
    
    // PCM data (little-endian 16-bit samples)
    for (int16_t sample : pcm_data) {
        wav_data.push_back((uint8_t)(sample & 0xFF));
        wav_data.push_back((uint8_t)((sample >> 8) & 0xFF));
    }
    
    return wav_data;
}

// Transcribe audio using OpenAI Whisper API
static std::string openai_whisper_transcribe(const std::vector<uint8_t> &audio_data)
{
    ESP_UTILS_LOGI("Transcribing audio with Whisper API, size: %zu bytes", audio_data.size());
    
    // Convert G711A to WAV
    std::vector<uint8_t> wav_data = convert_g711a_to_wav(audio_data);
    
    // Build URL - ensure base_url doesn't end with /
    std::string base_url = openai_chat.agent_info.base_url;
    ESP_UTILS_LOGI("Base URL before cleanup: '%s'", base_url.c_str());
    if (!base_url.empty() && base_url.back() == '/') {
        base_url.pop_back();
    }
    // Remove any trailing colons
    while (!base_url.empty() && base_url.back() == ':') {
        base_url.pop_back();
    }
    std::string url = base_url + "/audio/transcriptions";
    ESP_UTILS_LOGI("Whisper API URL: '%s'", url.c_str());
    ESP_UTILS_LOGI("URL length: %zu", url.length());
    
    // Create multipart/form-data body
    std::string boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW";
    std::vector<uint8_t> body;
    
    // Add file field
    std::string file_part = "--" + boundary + "\r\n";
    file_part += "Content-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n";
    file_part += "Content-Type: audio/wav\r\n\r\n";
    body.insert(body.end(), file_part.begin(), file_part.end());
    body.insert(body.end(), wav_data.begin(), wav_data.end());
    body.push_back('\r');
    body.push_back('\n');
    
    // Add model field
    std::string model_part = "--" + boundary + "\r\n";
    model_part += "Content-Disposition: form-data; name=\"model\"\r\n\r\n";
    model_part += "whisper-1\r\n";
    body.insert(body.end(), model_part.begin(), model_part.end());
    
    // Add language field (optional, but helps)
    std::string lang_part = "--" + boundary + "\r\n";
    lang_part += "Content-Disposition: form-data; name=\"language\"\r\n\r\n";
    lang_part += "ru\r\n"; // Russian language
    body.insert(body.end(), lang_part.begin(), lang_part.end());
    
    // Close boundary
    std::string end_boundary = "--" + boundary + "--\r\n";
    body.insert(body.end(), end_boundary.begin(), end_boundary.end());
    
    // Setup HTTP client
    esp_http_client_config_t config = {};
    config.url = url.c_str();
    config.event_handler = http_event_handler;
    config.timeout_ms = 30000;
    
    std::vector<uint8_t> response_data;
    config.user_data = &response_data;
    
    esp_http_client_handle_t client = esp_http_client_init(&config);
    if (!client) {
        ESP_UTILS_LOGE("Failed to initialize HTTP client");
        return "";
    }
    
    // Set headers
    std::string auth_header = "Bearer " + openai_chat.agent_info.api_key;
    esp_http_client_set_method(client, HTTP_METHOD_POST);
    esp_http_client_set_header(client, "Authorization", auth_header.c_str());
    std::string content_type = "multipart/form-data; boundary=" + boundary;
    esp_http_client_set_header(client, "Content-Type", content_type.c_str());
    esp_http_client_set_post_field(client, (char *)body.data(), body.size());
    
    // Perform request
    esp_err_t err = esp_http_client_perform(client);
    if (err == ESP_OK) {
        int status_code = esp_http_client_get_status_code(client);
        ESP_UTILS_LOGI("HTTP POST Status = %d, content_length = %lld", status_code, esp_http_client_get_content_length(client));
        
        if (status_code == 200 && response_data.size() > 0) {
            // Parse JSON response
            std::string response_str((char *)response_data.data(), response_data.size());
            ESP_UTILS_LOGI("Whisper response: %s", response_str.c_str());
            
            cJSON *json = cJSON_Parse(response_str.c_str());
            if (json) {
                cJSON *text_item = cJSON_GetObjectItem(json, "text");
                if (cJSON_IsString(text_item) && text_item->valuestring) {
                    std::string transcription = text_item->valuestring;
                    cJSON_Delete(json);
                    esp_http_client_cleanup(client);
                    ESP_UTILS_LOGI("Transcription: %s", transcription.c_str());
                    return transcription;
                }
                cJSON_Delete(json);
            }
        } else {
            ESP_UTILS_LOGE("Whisper API error, status: %d", status_code);
            if (response_data.size() > 0) {
                std::string error_str((char *)response_data.data(), response_data.size());
                ESP_UTILS_LOGE("Error response: %s", error_str.c_str());
            }
        }
    } else {
        ESP_UTILS_LOGE("HTTP POST request failed: %s", esp_err_to_name(err));
    }
    
    esp_http_client_cleanup(client);
    return "";
}

// Get chat completion from OpenAI Chat API
static std::string openai_chat_completion(const std::string &user_text)
{
    ESP_UTILS_LOGI("Getting chat completion for: %s", user_text.c_str());
    
    // Build URL - ensure base_url doesn't end with /
    std::string base_url = openai_chat.agent_info.base_url;
    if (!base_url.empty() && base_url.back() == '/') {
        base_url.pop_back();
    }
    std::string url = base_url + "/chat/completions";
    ESP_UTILS_LOGI("Chat API URL: %s", url.c_str());
    
    // Build JSON request
    cJSON *json = cJSON_CreateObject();
    cJSON_AddStringToObject(json, "model", openai_chat.agent_info.model.c_str());
    
    cJSON *messages = cJSON_CreateArray();
    
    // System message
    cJSON *system_msg = cJSON_CreateObject();
    cJSON_AddStringToObject(system_msg, "role", "system");
    cJSON_AddStringToObject(system_msg, "content", openai_chat.agent_info.system_prompt.c_str());
    cJSON_AddItemToArray(messages, system_msg);
    
    // User message
    cJSON *user_msg = cJSON_CreateObject();
    cJSON_AddStringToObject(user_msg, "role", "user");
    cJSON_AddStringToObject(user_msg, "content", user_text.c_str());
    cJSON_AddItemToArray(messages, user_msg);
    
    cJSON_AddItemToObject(json, "messages", messages);
    cJSON_AddNumberToObject(json, "max_tokens", 150);
    
    char *json_str = cJSON_PrintUnformatted(json);
    cJSON_Delete(json);
    
    if (!json_str) {
        ESP_UTILS_LOGE("Failed to create JSON");
        return "";
    }
    
    // Setup HTTP client
    esp_http_client_config_t config = {};
    config.url = url.c_str();
    config.event_handler = http_event_handler;
    config.timeout_ms = 30000;
    
    std::vector<uint8_t> response_data;
    config.user_data = &response_data;
    
    esp_http_client_handle_t client = esp_http_client_init(&config);
    if (!client) {
        ESP_UTILS_LOGE("Failed to initialize HTTP client");
        free(json_str);
        return "";
    }
    
    // Set headers
    std::string auth_header = "Bearer " + openai_chat.agent_info.api_key;
    esp_http_client_set_method(client, HTTP_METHOD_POST);
    esp_http_client_set_header(client, "Authorization", auth_header.c_str());
    esp_http_client_set_header(client, "Content-Type", "application/json");
    esp_http_client_set_post_field(client, json_str, strlen(json_str));
    
    // Perform request
    esp_err_t err = esp_http_client_perform(client);
    if (err == ESP_OK) {
        int status_code = esp_http_client_get_status_code(client);
        ESP_UTILS_LOGI("HTTP POST Status = %d, response_data size = %zu", status_code, response_data.size());
        
        if (status_code == 200) {
            if (response_data.size() > 0) {
                // Parse JSON response
                std::string response_str((char *)response_data.data(), response_data.size());
                ESP_UTILS_LOGI("Chat response: %s", response_str.c_str());
                
                cJSON *response_json = cJSON_Parse(response_str.c_str());
                if (response_json) {
                    cJSON *choices = cJSON_GetObjectItem(response_json, "choices");
                    if (cJSON_IsArray(choices) && cJSON_GetArraySize(choices) > 0) {
                        cJSON *first_choice = cJSON_GetArrayItem(choices, 0);
                        cJSON *message = cJSON_GetObjectItem(first_choice, "message");
                        if (message) {
                            cJSON *content = cJSON_GetObjectItem(message, "content");
                            if (cJSON_IsString(content) && content->valuestring) {
                                std::string reply = content->valuestring;
                                cJSON_Delete(response_json);
                                esp_http_client_cleanup(client);
                                free(json_str);
                                ESP_UTILS_LOGI("Chat reply: %s", reply.c_str());
                                return reply;
                            } else {
                                ESP_UTILS_LOGE("Content is not a string or is null");
                            }
                        } else {
                            ESP_UTILS_LOGE("Message object not found in choice");
                        }
                    } else {
                        ESP_UTILS_LOGE("Choices array is empty or not found, size: %d", 
                                      choices ? cJSON_GetArraySize(choices) : -1);
                    }
                    cJSON_Delete(response_json);
                } else {
                    ESP_UTILS_LOGE("Failed to parse JSON response");
                }
            } else {
                ESP_UTILS_LOGE("Chat API returned 200 but response_data is empty");
            }
        } else {
            ESP_UTILS_LOGE("Chat API error, status: %d", status_code);
            if (response_data.size() > 0) {
                std::string error_str((char *)response_data.data(), response_data.size());
                ESP_UTILS_LOGE("Error response: %s", error_str.c_str());
            }
        }
    } else {
        ESP_UTILS_LOGE("HTTP POST request failed: %s", esp_err_to_name(err));
    }
    
    esp_http_client_cleanup(client);
    free(json_str);
    return "";
}

// Generate speech using OpenAI TTS API
static std::vector<uint8_t> openai_tts_generate(const std::string &text)
{
    ESP_UTILS_LOGI("Generating TTS for: %s", text.c_str());
    
    // Build URL - ensure base_url doesn't end with /
    std::string base_url = openai_chat.agent_info.base_url;
    if (!base_url.empty() && base_url.back() == '/') {
        base_url.pop_back();
    }
    std::string url = base_url + "/audio/speech";
    ESP_UTILS_LOGI("TTS API URL: %s", url.c_str());
    
    // Build JSON request
    cJSON *json = cJSON_CreateObject();
    cJSON_AddStringToObject(json, "model", openai_chat.agent_info.voice_model.c_str());
    cJSON_AddStringToObject(json, "voice", openai_chat.agent_info.voice_name.c_str());
    cJSON_AddStringToObject(json, "input", text.c_str());
    
    char *json_str = cJSON_PrintUnformatted(json);
    cJSON_Delete(json);
    
    if (!json_str) {
        ESP_UTILS_LOGE("Failed to create JSON");
        return std::vector<uint8_t>();
    }
    
    // Setup HTTP client
    esp_http_client_config_t config = {};
    config.url = url.c_str();
    config.event_handler = http_event_handler;
    config.timeout_ms = 30000;
    
    std::vector<uint8_t> response_data;
    config.user_data = &response_data;
    
    esp_http_client_handle_t client = esp_http_client_init(&config);
    if (!client) {
        ESP_UTILS_LOGE("Failed to initialize HTTP client");
        free(json_str);
        return std::vector<uint8_t>();
    }
    
    // Set headers
    std::string auth_header = "Bearer " + openai_chat.agent_info.api_key;
    esp_http_client_set_method(client, HTTP_METHOD_POST);
    esp_http_client_set_header(client, "Authorization", auth_header.c_str());
    esp_http_client_set_header(client, "Content-Type", "application/json");
    esp_http_client_set_post_field(client, json_str, strlen(json_str));
    
    // Perform request
    esp_err_t err = esp_http_client_perform(client);
    if (err == ESP_OK) {
        int status_code = esp_http_client_get_status_code(client);
        ESP_UTILS_LOGI("HTTP POST Status = %d, content_length = %lld", status_code, esp_http_client_get_content_length(client));
        
        if (status_code == 200 && response_data.size() > 0) {
            ESP_UTILS_LOGI("TTS audio generated, size: %zu bytes", response_data.size());
            esp_http_client_cleanup(client);
            free(json_str);
            return response_data;
        } else {
            ESP_UTILS_LOGE("TTS API error, status: %d", status_code);
            if (response_data.size() > 0) {
                std::string error_str((char *)response_data.data(), response_data.size());
                ESP_UTILS_LOGE("Error response: %s", error_str.c_str());
            }
        }
    } else {
        ESP_UTILS_LOGE("HTTP POST request failed: %s", esp_err_to_name(err));
    }
    
    esp_http_client_cleanup(client);
    free(json_str);
    return std::vector<uint8_t>();
}

static void openai_process_audio_task(void *pv)
{
    std::unique_ptr<OpenAIProcessContext> ctx(reinterpret_cast<OpenAIProcessContext *>(pv));
    if (!ctx) {
        ESP_UTILS_LOGE("OpenAI process context is null");
        vTaskDelete(nullptr);
        return;
    }

    // Step 1: Transcribe audio to text
    std::string transcription = openai_whisper_transcribe(ctx->audio_data);
    if (transcription.empty()) {
        ESP_UTILS_LOGE("Failed to transcribe audio");
        vTaskDelete(nullptr);
        return;
    }

    // Step 2: Get chat completion
    std::string reply = openai_chat_completion(transcription);
    if (reply.empty()) {
        ESP_UTILS_LOGE("Failed to get chat completion");
        vTaskDelete(nullptr);
        return;
    }

    // Step 3: Generate TTS audio
    std::vector<uint8_t> tts_audio = openai_tts_generate(reply);
    if (tts_audio.empty()) {
        ESP_UTILS_LOGE("Failed to generate TTS audio");
        vTaskDelete(nullptr);
        return;
    }

    // Step 4: Save MP3 to temporary file and play it
    ESP_UTILS_LOGI("Playing TTS audio response, size: %zu bytes", tts_audio.size());
    
    // Save MP3 data to a temporary file
    // Try SD card first, then SPIFFS
    const char *temp_file_path = nullptr;
    const char *temp_file_url = nullptr;
    FILE *fp = nullptr;
    
    // Try SD card first (if available)
    temp_file_path = "/sdcard/openai_tts_temp.mp3";
    temp_file_url = "file://sdcard/openai_tts_temp.mp3";
    fp = fopen(temp_file_path, "wb");
    
    if (!fp) {
        ESP_UTILS_LOGW("Failed to open temp file on SD card: %s (errno: %d, %s), trying SPIFFS", 
                      temp_file_path, errno, strerror(errno));
        // Try SPIFFS
        temp_file_path = "/spiffs/openai_tts_temp.mp3";
        temp_file_url = "file://spiffs/openai_tts_temp.mp3";
        fp = fopen(temp_file_path, "wb");
        
        if (!fp) {
            ESP_UTILS_LOGE("Failed to open temp file on SPIFFS: %s (errno: %d, %s)", 
                          temp_file_path, errno, strerror(errno));
            change_speaking_state(false);
            vTaskDelete(nullptr);
            return;
        }
    }
    
    ESP_UTILS_LOGI("Opened file for writing: %s", temp_file_path);
    
    // Write data in chunks to avoid issues
    size_t total_written = 0;
    const size_t chunk_size = 4096;
    for (size_t offset = 0; offset < tts_audio.size(); offset += chunk_size) {
        size_t remaining = tts_audio.size() - offset;
        size_t to_write = (remaining > chunk_size) ? chunk_size : remaining;
        size_t written = fwrite(tts_audio.data() + offset, 1, to_write, fp);
        total_written += written;
        
        if (written != to_write) {
            ESP_UTILS_LOGE("Failed to write chunk at offset %zu: %zu/%zu bytes (errno: %d, %s)", 
                          offset, written, to_write, errno, strerror(errno));
            fclose(fp);
            remove(temp_file_path);
            change_speaking_state(false);
            vTaskDelete(nullptr);
            return;
        }
        
        // Flush periodically
        if (offset % (chunk_size * 4) == 0) {
            fflush(fp);
        }
    }
    
    // Final flush
    fflush(fp);
    int fclose_ret = fclose(fp);
    
    if (total_written != tts_audio.size()) {
        ESP_UTILS_LOGE("Failed to write all audio data: %zu/%zu bytes written", total_written, tts_audio.size());
        remove(temp_file_path);
        change_speaking_state(false);
        vTaskDelete(nullptr);
        return;
    }
    
    if (fclose_ret != 0) {
        ESP_UTILS_LOGW("fclose returned error: %d (errno: %d, %s)", fclose_ret, errno, strerror(errno));
    }
    
    ESP_UTILS_LOGI("Saved MP3 to %s, size: %zu bytes", temp_file_path, total_written);
    
    // Play the MP3 file using audio_prompt_play
    change_speaking_state(true);
    esp_err_t ret = audio_prompt_play_with_block(temp_file_url, -1);
    if (ret != ESP_OK) {
        ESP_UTILS_LOGE("Failed to play audio file: %s (error: %s)", temp_file_url, esp_err_to_name(ret));
    } else {
        ESP_UTILS_LOGI("Successfully started playing audio file: %s", temp_file_url);
    }
    
    // Clean up temporary file after a delay to ensure playback has started
    vTaskDelay(pdMS_TO_TICKS(100));
    if (remove(temp_file_path) != 0) {
        ESP_UTILS_LOGW("Failed to remove temp file: %s (errno: %d)", temp_file_path, errno);
    } else {
        ESP_UTILS_LOGI("Removed temp file: %s", temp_file_path);
    }
    
    change_speaking_state(false);

    vTaskDelete(nullptr);
}

static bool schedule_openai_processing(const std::vector<uint8_t> &audio_data)
{
    OpenAIProcessContext *ctx = new (std::nothrow) OpenAIProcessContext();
    if (!ctx) {
        ESP_UTILS_LOGE("Failed to allocate OpenAIProcessContext");
        return false;
    }
    ctx->audio_data = audio_data;

    BaseType_t ret = xTaskCreatePinnedToCore(
                         openai_process_audio_task,
                         "openai_proc",
                         OPENAI_PROCESS_TASK_STACK / sizeof(StackType_t),
                         ctx,
                         OPENAI_PROCESS_TASK_PRIO,
                         nullptr,
                         0
                     );
    if (ret != pdPASS) {
        ESP_UTILS_LOGE("Failed to create OpenAI process task");
        delete ctx;
        return false;
    }
    return true;
}

static void recorder_event_callback_fn(void *event, void *ctx)
{
    if (!openai_chat.chat_start) {
        ESP_UTILS_LOGW("OpenAI chat is not started, skip AFE event (chat_start=%d)", openai_chat.chat_start);
        return;
    }
    if (openai_chat.chat_pause) {
        ESP_UTILS_LOGD("chat is paused, skip AFE event");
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
        // Process any buffered audio after wakeup
        {
            std::vector<uint8_t> audio_copy;
            {
                std::lock_guard<std::recursive_mutex> lock(openai_chat.chat_mutex);
                if (!openai_chat.audio_buffer.empty()) {
                    audio_copy = openai_chat.audio_buffer;
                    openai_chat.audio_buffer.clear();
                    openai_chat.recording_audio = false;
                }
            }
            if (!audio_copy.empty()) {
                ESP_UTILS_LOGI("Processing audio after wakeup, size: %zu bytes", audio_copy.size());
                if (!schedule_openai_processing(audio_copy)) {
                    ESP_UTILS_LOGE("Failed to schedule OpenAI processing task");
                }
            }
        }
        break;
    case ESP_GMF_AFE_EVT_VAD_START:
        ESP_UTILS_LOGI("vad start - starting audio recording");
        {
            std::lock_guard<std::recursive_mutex> lock(openai_chat.chat_mutex);
            openai_chat.audio_buffer.clear();
            openai_chat.recording_audio = true;
            ESP_UTILS_LOGI("Audio buffer cleared, recording started. Buffer size: %zu", openai_chat.audio_buffer.size());
        }
        break;
    case ESP_GMF_AFE_EVT_VAD_END:
        ESP_UTILS_LOGI("vad end");
        {
            std::vector<uint8_t> audio_copy;
            {
                std::lock_guard<std::recursive_mutex> lock(openai_chat.chat_mutex);
                openai_chat.recording_audio = false;
                if (!openai_chat.audio_buffer.empty()) {
                    audio_copy = openai_chat.audio_buffer;
                    openai_chat.audio_buffer.clear();
                }
            }

            if (!audio_copy.empty()) {
                ESP_UTILS_LOGI("Audio buffer size: %zu bytes, processing with OpenAI API", audio_copy.size());
                if (!schedule_openai_processing(audio_copy)) {
                    ESP_UTILS_LOGE("Failed to schedule OpenAI processing task");
                }
            }
        }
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
            if (chat->recording_audio && ret > 0) {
                std::lock_guard<std::recursive_mutex> lock(chat->chat_mutex);
                chat->audio_buffer.insert(chat->audio_buffer.end(), data, data + ret);
                if (chat->audio_buffer.size() % 16384 == 0) { // Log every 16KB
                    ESP_UTILS_LOGD("Audio buffer growing: %zu bytes", chat->audio_buffer.size());
                }
            }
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

    init_audio_buffer();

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
    // Ensure base_url doesn't end with / or :
    while (!openai_chat.agent_info.base_url.empty() && 
           (openai_chat.agent_info.base_url.back() == '/' || openai_chat.agent_info.base_url.back() == ':')) {
        openai_chat.agent_info.base_url.pop_back();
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
    ESP_UTILS_LOGI("OpenAI API Key: %s", agent_info.api_key.empty() ? "NOT SET!" : "SET");
    ESP_UTILS_LOGI("OpenAI Base URL: %s", agent_info.base_url.c_str());
    ESP_UTILS_LOGI("OpenAI Model: %s", agent_info.model.c_str());
    ESP_UTILS_LOGI("OpenAI Voice Model: %s", agent_info.voice_model.c_str());
    ESP_UTILS_LOGI("OpenAI Voice Name: %s", agent_info.voice_name.c_str());
    
    if (agent_info.api_key.empty()) {
        ESP_UTILS_LOGW("WARNING: OpenAI API key is not set! Please configure it in menuconfig.");
    }
    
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

