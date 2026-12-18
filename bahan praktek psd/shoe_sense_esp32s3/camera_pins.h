#pragma once

// Definisi pin kamera berdasarkan pilihan board di config.h

#if defined(CAMERA_MODEL_ESP32S3_EYE)
  // Freenove ESP32-S3-WROOM CAM / ESP32-S3-EYE / Generic ESP32-S3 N16R8 CAM
  #define BOARD_NAME       "ESP32-S3 CAM (EYE/Freenove)"
  #define PWDN_GPIO_NUM    -1
  #define RESET_GPIO_NUM   -1
  #define XCLK_GPIO_NUM    15
  #define SIOD_GPIO_NUM    4
  #define SIOC_GPIO_NUM    5

  #define Y9_GPIO_NUM      16
  #define Y8_GPIO_NUM      17
  #define Y7_GPIO_NUM      18
  #define Y6_GPIO_NUM      12
  #define Y5_GPIO_NUM      10
  #define Y4_GPIO_NUM      8
  #define Y3_GPIO_NUM      9
  #define Y2_GPIO_NUM      11
  #define VSYNC_GPIO_NUM   6
  #define HREF_GPIO_NUM    7
  #define PCLK_GPIO_NUM    13

#elif defined(CAMERA_MODEL_XIAO_ESP32S3)
  // Seeed Studio XIAO ESP32S3 Sense
  #define BOARD_NAME       "XIAO ESP32S3 Sense"
  #define PWDN_GPIO_NUM    -1
  #define RESET_GPIO_NUM   -1
  #define XCLK_GPIO_NUM    10
  #define SIOD_GPIO_NUM    40
  #define SIOC_GPIO_NUM    39

  #define Y9_GPIO_NUM      48
  #define Y8_GPIO_NUM      11
  #define Y7_GPIO_NUM      12
  #define Y6_GPIO_NUM      14
  #define Y5_GPIO_NUM      16
  #define Y4_GPIO_NUM      18
  #define Y3_GPIO_NUM      17
  #define Y2_GPIO_NUM      15
  #define VSYNC_GPIO_NUM   38
  #define HREF_GPIO_NUM    47
  #define PCLK_GPIO_NUM    13

#elif defined(CAMERA_MODEL_AI_THINKER)
  // ESP32-CAM AI-Thinker standar (OV2640)
  #define BOARD_NAME       "ESP32-CAM AI-Thinker"
  #define PWDN_GPIO_NUM    32
  #define RESET_GPIO_NUM   -1
  #define XCLK_GPIO_NUM    0
  #define SIOD_GPIO_NUM    26
  #define SIOC_GPIO_NUM    27

  #define Y9_GPIO_NUM      35
  #define Y8_GPIO_NUM      34
  #define Y7_GPIO_NUM      39
  #define Y6_GPIO_NUM      36
  #define Y5_GPIO_NUM      21
  #define Y4_GPIO_NUM      19
  #define Y3_GPIO_NUM      18
  #define Y2_GPIO_NUM      5
  #define VSYNC_GPIO_NUM   25
  #define HREF_GPIO_NUM    23
  #define PCLK_GPIO_NUM    22

#else
  #error "Pilih salah satu CAMERA_MODEL_* di file config.h!"
#endif
