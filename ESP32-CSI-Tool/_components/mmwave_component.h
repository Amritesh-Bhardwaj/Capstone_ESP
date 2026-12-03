#ifndef ESP32_CSI_MMWAVE_COMPONENT_H
#define ESP32_CSI_MMWAVE_COMPONENT_H

// Waveshare HMMD mmWave Sensor (S3KM1110, 24 GHz) on UART2.
//
// Wiring: sensor TX -> GPIO16, sensor RX -> GPIO17, 3V3, GND.
// The radar is switched to report mode at boot, and every complete frame it
// sends (reports F4 F3 F2 F1 .. F8 F7 F6 F5, command ACKs FD FC FB FA .. 04 03
// 02 01) is forwarded verbatim as one line:
//
//     MMWAVE,<esp_timer_us>,<frame as hex>
//
// Decoding lives on the host (har/mmwave.py) so the firmware never has to
// change if the field layout turns out to differ from the wiki. Lines are
// printed under the CSI mutex, so they can never land inside a CSI_DATA row;
// the host CSI parser ignores anything not starting with "CSI_DATA,".

#include <string.h>
#include "driver/uart.h"
#include "esp_timer.h"

#define MMWAVE_UART UART_NUM_2
#define MMWAVE_RX_PIN 16
#define MMWAVE_TX_PIN 17
#define MMWAVE_BAUD 115200
#define MMWAVE_MAX_FRAME 128

static const uint8_t MMWAVE_HEADS[2][4] = {{0xF4, 0xF3, 0xF2, 0xF1}, {0xFD, 0xFC, 0xFB, 0xFA}};
static const uint8_t MMWAVE_TAILS[2][4] = {{0xF8, 0xF7, 0xF6, 0xF5}, {0x04, 0x03, 0x02, 0x01}};

// Command 0x0012, parameter 0x0000 = 4: report mode (wiki, "Report Mode").
static const uint8_t MMWAVE_REPORT_MODE[] = {0xFD, 0xFC, 0xFB, 0xFA, 0x08, 0x00, 0x12, 0x00,
                                             0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x04, 0x03,
                                             0x02, 0x01};

static void mmwave_emit(const uint8_t *frame, size_t n) {
    static char line[24 + 2 * MMWAVE_MAX_FRAME + 2];
    int at = sprintf(line, "MMWAVE,%lld,", (long long) esp_timer_get_time());
    for (size_t i = 0; i < n; i++) at += sprintf(line + at, "%02X", frame[i]);
    line[at++] = '\n';
    line[at] = 0;
    xSemaphoreTake(mutex, portMAX_DELAY);
    printf("%s", line);
    fflush(stdout);
    xSemaphoreGive(mutex);
}

// The latest report frame, for the mesh to relay inside its ESP-NOW
// broadcasts: a node on a power bank has no other way off the board.
static portMUX_TYPE mmwave_mux = portMUX_INITIALIZER_UNLOCKED;
static uint8_t mmwave_last[MMWAVE_MAX_FRAME];
static size_t mmwave_last_len = 0;
static uint16_t mmwave_last_seq = 0;   // 0 = no report yet

static void mmwave_store(const uint8_t *frame, size_t n) {
    portENTER_CRITICAL(&mmwave_mux);
    memcpy(mmwave_last, frame, n);
    mmwave_last_len = n;
    mmwave_last_seq = mmwave_last_seq == 0xFFFF ? 1 : mmwave_last_seq + 1;
    portEXIT_CRITICAL(&mmwave_mux);
}

// Copies the latest report into out (cap bytes). Returns its length, 0 if none.
size_t mmwave_latest(uint8_t *out, size_t cap, uint16_t *seq) {
    portENTER_CRITICAL(&mmwave_mux);
    size_t n = mmwave_last_len <= cap ? mmwave_last_len : 0;
    if (n) memcpy(out, mmwave_last, n);
    *seq = mmwave_last_seq;
    portEXIT_CRITICAL(&mmwave_mux);
    return n;
}

static void mmwave_task(void *) {
    uint8_t buf[MMWAVE_MAX_FRAME];
    size_t n = 0, total = 0;
    int kind = -1;
    int64_t last_report = 0;

    while (true) {
        // No report for 3 s (boot, or the radar reset): ask for report mode again.
        if (esp_timer_get_time() - last_report > 3000000) {
            uart_write_bytes(MMWAVE_UART, (const char *) MMWAVE_REPORT_MODE, sizeof(MMWAVE_REPORT_MODE));
            last_report = esp_timer_get_time();
        }
        uint8_t b;
        if (uart_read_bytes(MMWAVE_UART, &b, 1, pdMS_TO_TICKS(200)) != 1) continue;

        if (n < 4) {
            // Matching a header. On a mismatch, restart -- this byte may itself
            // begin a header. Normal-mode text ("ON", "Range 12") falls through here.
            bool ok = false;
            for (int k = 0; k < 2 && !ok; k++) {
                if ((n == 0 || kind == k) && b == MMWAVE_HEADS[k][n]) { kind = k; ok = true; }
            }
            if (!ok) {
                n = 0; kind = -1;
                for (int k = 0; k < 2; k++) if (b == MMWAVE_HEADS[k][0]) { kind = k; ok = true; }
                if (!ok) continue;
            }
            buf[n++] = b;
            continue;
        }

        buf[n++] = b;
        if (n == 6) {
            total = 4 + 2 + (size_t) (buf[4] | (buf[5] << 8)) + 4;
            if (total > MMWAVE_MAX_FRAME) { n = 0; kind = -1; }
            continue;
        }
        if (n < 6 || n < total) continue;

        if (memcmp(buf + total - 4, MMWAVE_TAILS[kind], 4) == 0) {
            if (kind == 0) {
                last_report = esp_timer_get_time();
                mmwave_store(buf, total);
            }
            mmwave_emit(buf, total);
        }
        n = 0; kind = -1;
    }
}

void mmwave_init() {
    uart_config_t cfg = {};
    cfg.baud_rate = MMWAVE_BAUD;
    cfg.data_bits = UART_DATA_8_BITS;
    cfg.parity = UART_PARITY_DISABLE;
    cfg.stop_bits = UART_STOP_BITS_1;
    cfg.flow_ctrl = UART_HW_FLOWCTRL_DISABLE;
    cfg.source_clk = UART_SCLK_APB;
    ESP_ERROR_CHECK(uart_driver_install(MMWAVE_UART, 1024, 0, 0, NULL, 0));
    ESP_ERROR_CHECK(uart_param_config(MMWAVE_UART, &cfg));
    ESP_ERROR_CHECK(uart_set_pin(MMWAVE_UART, MMWAVE_TX_PIN, MMWAVE_RX_PIN, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE));
    xTaskCreate(mmwave_task, "mmwave", 4096, NULL, 3, NULL);
}

#endif //ESP32_CSI_MMWAVE_COMPONENT_H
