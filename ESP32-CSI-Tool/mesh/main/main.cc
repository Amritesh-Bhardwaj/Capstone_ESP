// Mesh build: every node broadcasts ESP-NOW frames at a fixed rate and records
// the CSI of the frames the other nodes send. Three nodes give 6 directed
// links, with no dependence on a router's traffic (which on channel 6 came and
// went, see docs/CONTEXT.md section 13).
//
// One image for every board. Each node takes a mesh MAC of 1A:<last 5 bytes of
// its factory MAC>; 0x1A is locally administered, so it cannot collide with a
// real device, and the CSI callback keeps only frames from that prefix.
//
// Output is the passive CSI_DATA format with one change: the second field
// (the project type) is this node's own mesh MAC, so a row reads
//     CSI_DATA,<receiver mac>,<transmitter mac>,<rssi>,...
// and csi_pipeline.parse_line accepts it unchanged.

#include <stdio.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_system.h"
#include "esp_spi_flash.h"
#include "freertos/event_groups.h"
#include "esp_wifi.h"
#include "esp_now.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "nvs_flash.h"

#include "../../_components/nvs_component.h"
#include "../../_components/sd_component.h"
#include "../../_components/csi_component.h"
#include "../../_components/time_component.h"
#include "../../_components/input_component.h"
// The radar driver uses UART2 on GPIO16/17, which only the classic ESP32 has
// (the C3 has two UARTs and GPIO0-21). The radar is wired to the ESP32 node.
#if CONFIG_IDF_TARGET_ESP32
#include "../../_components/mmwave_component.h"
#endif

#define MESH_MAC_PREFIX 0x1A

static const uint8_t BROADCAST[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
static char mesh_mac_str[18];
static uint32_t tx_seq = 0;

static void mesh_csi_cb(void *ctx, wifi_csi_info_t *info) {
    // Other transmitters on the channel (APs, phones) would roughly double the
    // serial load and are not part of the experiment.
    if (info->mac[0] != MESH_MAC_PREFIX) return;
    _wifi_csi_cb(ctx, info);
}

// ESP-NOW payload. The radar node appends its latest radar report so that
// whichever node is plugged into the laptop prints it: the only way data
// leaves a board is its own USB cable, and the radar node may be on a
// power bank.
#define MESH_RADAR_MAX 64
typedef struct __attribute__((packed)) {
    uint32_t seq;
    uint16_t radar_seq;   // 0 = no radar on this node, or no report yet
    uint8_t radar_len;
    uint8_t radar[MESH_RADAR_MAX];
} mesh_payload_t;
#define MESH_HEADER_LEN 7

static mesh_payload_t tx_payload;

static void mesh_send(void *) {
    tx_payload.seq = ++tx_seq;
    size_t radar_len = 0;
#if CONFIG_IDF_TARGET_ESP32
    radar_len = mmwave_latest(tx_payload.radar, MESH_RADAR_MAX, &tx_payload.radar_seq);
#endif
    if (!radar_len) tx_payload.radar_seq = 0;
    tx_payload.radar_len = (uint8_t) radar_len;
    esp_now_send(BROADCAST, (const uint8_t *) &tx_payload, MESH_HEADER_LEN + radar_len);
}

// A peer's radar report, printed once per report (each is resent ~4 times at
// 40 Hz against the radar's 10 Hz):  MMWAVE,<us>,<frame hex>,<source mesh mac>
static struct { uint8_t mac[6]; uint16_t seq; } radar_seen[4];

static void mesh_recv_cb(const uint8_t *mac, const uint8_t *data, int len) {
    if (mac[0] != MESH_MAC_PREFIX || len < MESH_HEADER_LEN) return;
    mesh_payload_t p = {};
    memcpy(&p, data, len < (int) sizeof(p) ? len : sizeof(p));
    if (p.radar_seq == 0 || p.radar_len == 0 || p.radar_len > MESH_RADAR_MAX ||
        MESH_HEADER_LEN + p.radar_len > len) return;

    int slot = -1, free_slot = -1;
    for (int i = 0; i < 4; i++) {
        if (memcmp(radar_seen[i].mac, mac, 6) == 0) { slot = i; break; }
        if (free_slot < 0 && radar_seen[i].mac[0] == 0) free_slot = i;
    }
    if (slot < 0) {
        if (free_slot < 0) return;
        slot = free_slot;
        memcpy(radar_seen[slot].mac, mac, 6);
    } else if (radar_seen[slot].seq == p.radar_seq) {
        return;   // already printed this report
    }
    radar_seen[slot].seq = p.radar_seq;

    static char line[24 + 2 * MESH_RADAR_MAX + 24];
    int at = sprintf(line, "MMWAVE,%lld,", (long long) esp_timer_get_time());
    for (int i = 0; i < p.radar_len; i++) at += sprintf(line + at, "%02X", p.radar[i]);
    at += sprintf(line + at, ",%02X:%02X:%02X:%02X:%02X:%02X\n", mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]);
    xSemaphoreTake(mutex, portMAX_DELAY);
    printf("%s", line);
    fflush(stdout);
    xSemaphoreGive(mutex);
}

// Repeated, not just at boot: the host may start after the board, and a board
// that hears no peer prints nothing else that says which node it is.
static void mesh_announce(void *) {
    xSemaphoreTake(mutex, portMAX_DELAY);
    printf("MESH_NODE,%s,channel=%d,tx_hz=%d\n", mesh_mac_str, CONFIG_WIFI_CHANNEL, CONFIG_MESH_TX_HZ);
    fflush(stdout);
    xSemaphoreGive(mutex);
}

static void mesh_init() {
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));

    uint8_t mac[6];
    ESP_ERROR_CHECK(esp_read_mac(mac, ESP_MAC_WIFI_STA));
    mac[0] = MESH_MAC_PREFIX;
    ESP_ERROR_CHECK(esp_wifi_set_mac(WIFI_IF_STA, mac));
    sprintf(mesh_mac_str, "%02X:%02X:%02X:%02X:%02X:%02X", mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]);

    // India: channels 1-13. Set explicitly so channel 13 never depends on the
    // library's default country.
    wifi_country_t country = {};
    memcpy(country.cc, "IN", 3);
    country.schan = 1;
    country.nchan = 13;
    country.policy = WIFI_COUNTRY_POLICY_MANUAL;
    ESP_ERROR_CHECK(esp_wifi_set_country(&country));

    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_wifi_set_channel(CONFIG_WIFI_CHANNEL, WIFI_SECOND_CHAN_NONE));

    // Legacy 6 Mbps, the same PHY every frame in the existing dataset used:
    // LLTF-only CSI with 64 subcarriers, so the pipeline needs no change.
    ESP_ERROR_CHECK(esp_now_init());
    ESP_ERROR_CHECK(esp_wifi_config_espnow_rate(WIFI_IF_STA, WIFI_PHY_RATE_6M));
    esp_now_peer_info_t peer = {};
    memcpy(peer.peer_addr, BROADCAST, 6);
    peer.channel = 0;  // current channel
    peer.ifidx = WIFI_IF_STA;
    peer.encrypt = false;
    ESP_ERROR_CHECK(esp_now_add_peer(&peer));
    ESP_ERROR_CHECK(esp_now_register_recv_cb(mesh_recv_cb));

    // Promiscuous so CSI is reported for frames not addressed to us; ESP-NOW
    // rides on management (action) frames.
    wifi_promiscuous_filter_t filt = {};
    filt.filter_mask = WIFI_PROMIS_FILTER_MASK_MGMT | WIFI_PROMIS_FILTER_MASK_DATA;
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous_filter(&filt));
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous(true));

    wifi_csi_config_t csi = {};
    csi.lltf_en = 1;
    csi.htltf_en = 1;
    csi.stbc_htltf2_en = 1;
    csi.ltf_merge_en = 1;
    csi.channel_filter_en = 0;
    csi.manu_scale = 0;
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(&mesh_csi_cb, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));

    esp_timer_create_args_t targs = {};
    targs.callback = &mesh_send;
    targs.name = "mesh_tx";
    esp_timer_handle_t timer;
    ESP_ERROR_CHECK(esp_timer_create(&targs, &timer));
    ESP_ERROR_CHECK(esp_timer_start_periodic(timer, 1000000 / CONFIG_MESH_TX_HZ));

    esp_timer_create_args_t aargs = {};
    aargs.callback = &mesh_announce;
    aargs.name = "mesh_announce";
    esp_timer_handle_t announce;
    ESP_ERROR_CHECK(esp_timer_create(&aargs, &announce));
    ESP_ERROR_CHECK(esp_timer_start_periodic(announce, 5000000));
}

extern "C" void app_main(void) {
    nvs_init();
    sd_init();
    mesh_init();
    project_type = mesh_mac_str;
    mesh_announce(NULL);
#if CONFIG_IDF_TARGET_ESP32
    mmwave_init();
#endif
    input_loop();
}
