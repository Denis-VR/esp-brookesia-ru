/*
 * SPDX-FileCopyrightText: 2025 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <string>
#include "esp_err.h"
#include "boost/signals2/signal.hpp"

struct OpenAIChatAgentInfo {
    void dump() const;
    bool isValid() const;

    std::string api_key;
    std::string model;              // e.g., "gpt-4", "gpt-3.5-turbo"
    std::string voice_model;         // e.g., "tts-1", "tts-1-hd"
    std::string voice_name;          // e.g., "alloy", "echo", "fable", "onyx", "nova", "shimmer"
    std::string system_prompt;       // System prompt for the AI
    std::string base_url;            // API base URL (default: "https://api.openai.com/v1")
};

struct OpenAIChatRobotInfo {
    void dump() const;
    bool isValid() const;

    std::string name;
    std::string description;
};

extern boost::signals2::signal<void(const std::string &emoji)> openai_chat_emoji_signal;
extern boost::signals2::signal<void(bool is_speaking)> openai_chat_speaking_signal;
extern boost::signals2::signal<void(void)> openai_chat_response_signal;
extern boost::signals2::signal<void(bool is_wake_up)> openai_chat_wake_up_signal;
extern boost::signals2::signal<void(void)> openai_chat_websocket_disconnected_signal;
extern boost::signals2::signal<void(int code)> openai_chat_error_signal;

/**
 * @brief  Initialize the OpenAI chat application
 *
 * @return
 *       - ESP_OK  On success
 *       - Other   Appropriate esp_err_t error code on failure
 */
esp_err_t openai_chat_app_init(void);

esp_err_t openai_chat_app_start(const OpenAIChatAgentInfo &agent_info, const OpenAIChatRobotInfo &robot_info);

esp_err_t openai_chat_app_stop(void);

void openai_chat_app_resume(void);

void openai_chat_app_pause(void);

void openai_chat_app_wakeup(void);

void openai_chat_app_sleep(void);

void openai_chat_app_interrupt(void);

