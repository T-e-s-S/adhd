#pragma once

#include <Arduino_GFX.h>

class Dashboard {
public:
    bool dirty = true;
    bool home() const { return screen == Screen::Home; }
    void receive(int byte, uint32_t now);
    const char *tap(int x, int y, uint32_t now);
    void tick(uint32_t now);
    void draw(Arduino_GFX &display, bool touchReady);

private:
    enum class Screen { Home, Waiting, Reply };
    Screen screen = Screen::Home;
    int values[4] = {-1, -1, -1, -1};
    uint32_t lastUpdate = 0;
    bool online = false;
    int selected = 0;
    char line[128] = {};
    size_t used = 0;
    String status;
    String answer;
    size_t page = 0;
    size_t nextPage = 0;
    void handleLine(uint32_t now);
};
