// Based on the graphics and serial tests in waveshare-ide (0e57be9).
#include <Arduino.h>
#include <Wire.h>
#include <Arduino_GFX.h>
#include <databus/Arduino_ESP32QSPI.h>
#include <display/Arduino_CO5300.h>
#include <canvas/Arduino_Canvas.h>
#include <TouchDrvCSTXXX.hpp>
#include "pin_config.h"
#include "dashboard.h"

static Arduino_ESP32QSPI bus(
    LCD_CS, LCD_SCLK, LCD_SDIO0, LCD_SDIO1, LCD_SDIO2, LCD_SDIO3);
static Arduino_CO5300 panel(&bus, LCD_RESET, 0, LCD_WIDTH, LCD_HEIGHT, 6, 0, 0, 0);
static Arduino_Canvas canvas(LCD_WIDTH, LCD_HEIGHT, &panel);
static Arduino_GFX *display = &panel;
static TouchDrvCST92xx touch;
static volatile bool touchPending = false;
static bool displayReady = false;
static bool touchReady = false;
static Dashboard dashboard;

void IRAM_ATTR onTouchInterrupt() {
    touchPending = true;
}

void setup() {
    // Buffer incoming text while the display is transferring a frame.
    Serial.setRxBufferSize(4096);
    Serial.begin(115200);
    displayReady = panel.begin();
    if (!displayReady) {
        Serial.println("ERROR: CO5300 initialization failed");
        return;
    }
    // Draw directly to the panel if there is no room for a full frame in PSRAM.
    if (canvas.begin(GFX_SKIP_OUTPUT_BEGIN)) display = &canvas;
    panel.setBrightness(128);
    display->setTextWrap(false);

    // SensorLib sets the I2C pins and starts Wire inside touch.begin().
    touch.setPins(TP_RESET, TP_INT);
    touchReady = touch.begin(Wire, CST92XX_SLAVE_ADDRESS, IIC_SDA, IIC_SCL);
    if (touchReady) {
        pinMode(TP_INT, INPUT_PULLUP);
        attachInterrupt(digitalPinToInterrupt(TP_INT), onTouchInterrupt, FALLING);
    }
    Serial.printf("ADHD display OK | touch=%s | PSRAM=%lu bytes\n",
                  touchReady ? "OK" : "unavailable", (unsigned long)ESP.getPsramSize());
    dashboard.draw(*display, touchReady);
}

void loop() {
    static uint32_t lastPoll = 0, lastDraw = 0, lastContact = 0;
    const uint32_t now = millis();
    if (!displayReady) {
        delay(1000);
        return;
    }
    // Bound serial work so a burst of answer text cannot starve touch input.
    for (int n = 0; n < 256 && Serial.available(); ++n) {
        dashboard.receive(Serial.read(), now);
    }
    if (touchPending) {
        noInterrupts();
        touchPending = false;
        interrupts();
        int16_t x[2], y[2];
        if (touch.getPoint(x, y, 2)) {
            // A held finger can produce several interrupts. Only act on first contact.
            if (now - lastContact > 350) {
                const char *request = dashboard.tap(x[0], y[0], now);
                if (request) {
                    Serial.printf("ADHD1 ASK %s\n", request);
                }
            }
            lastContact = now;
        }
    }
    dashboard.tick(now);
    if (Serial && dashboard.home() && now - lastPoll >= 3000) {
        Serial.println("ADHD1 READY");
        lastPoll = now;
    }
    if (dashboard.dirty && now - lastDraw >= 120) {
        dashboard.draw(*display, touchReady);
        lastDraw = now;
    }
    delay(2);
}
