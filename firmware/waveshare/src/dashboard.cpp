#include "dashboard.h"
#include "pin_config.h"

namespace {
constexpr int Center = LCD_WIDTH / 2;
constexpr int TileWidth = 154, TileHeight = 112;
constexpr uint16_t Card = RGB565(18, 27, 38);
constexpr uint16_t Subtle = RGB565(164, 184, 200);
constexpr uint16_t Mint = RGB565(93, 240, 197);

struct Tile {
    const char *label;
    int x, y;
    uint16_t color;
};

constexpr Tile tiles[] = {
    {"CPU", 73, 111, Mint},
    {"RAM", 239, 111, RGB565(117, 184, 255)},
    {"DISK", 73, 235, RGB565(204, 151, 255)},
    {"BATTERY", 239, 235, RGB565(255, 194, 92)},
};

void label(Arduino_GFX &display, int center, int y, int size, uint16_t color, const String &text) {
    // Built-in font uses six pixels per character at size 1.
    display.setTextColor(color);
    display.setTextSize(size);
    display.setCursor(center - 3 * size * static_cast<int>(text.length()), y);
    display.print(text);
}

size_t drawPage(Arduino_GFX &display, const String &text, size_t start) {
    constexpr size_t columns = 27;
    for (int row = 0; row < 10 && start < text.length(); ++row) {
        size_t end = start + columns;
        if (end >= text.length()) {
            end = text.length();
        } else {
            size_t space = end;
            while (space > start && text[space] != ' ') --space;
            if (space > start) end = space;
        }
        label(display, Center, 112 + 24 * row, 2, RGB565_WHITE, text.substring(start, end));
        start = end;
        while (start < text.length() && text[start] == ' ') ++start;
    }
    return start;
}
}  // namespace

void Dashboard::receive(int byte, uint32_t now) {
    if (byte == '\r') return;
    if (byte == '\n') {
        if (used < sizeof(line)) {
            line[used] = 0;
            handleLine(now);
        }
        used = 0;
    } else if (byte < 32 || byte > 126 || used >= sizeof(line) - 1) {
        used = sizeof(line);  // Discard the whole malformed frame until newline.
    } else {
        line[used++] = static_cast<char>(byte);
    }
}

void Dashboard::handleLine(uint32_t now) {
    if (strncmp(line, "ADHD1 ", 6) != 0) return;
    const char *payload = line + 6;
    if (home()) {
        int stats[4];
        if (sscanf(payload, "STATS %d %d %d %d", &stats[0], &stats[1], &stats[2], &stats[3]) != 4) return;
        for (int value : stats) {
            if (value < -1 || value > 100) return;
        }
        dirty = dirty || !online || memcmp(values, stats, sizeof(stats)) != 0;
        memcpy(values, stats, sizeof(stats));
        online = true;
    } else if (screen == Screen::Waiting) {
        if (strncmp(payload, "TOOL ", 5) == 0) {
            status = payload + 5;
        } else if (strncmp(payload, "TEXT ", 5) == 0) {
            if (answer.length() + strlen(payload + 5) <= 600) answer += payload + 5;
        } else if (strcmp(payload, "DONE") == 0) {
            if (!answer.length()) answer = "No answer received.";
            screen = Screen::Reply;
        } else if (strncmp(payload, "ERROR ", 6) == 0) {
            answer = payload + 6;
            screen = Screen::Reply;
        } else {
            return;
        }
        dirty = true;
    } else {
        return;
    }
    lastUpdate = now;
}

const char *Dashboard::tap(int x, int y, uint32_t now) {
    if (screen == Screen::Reply) {
        if (nextPage > page && nextPage < answer.length()) {
            page = nextPage;
        } else {
            screen = Screen::Home;
            online = false;
        }
        dirty = true;
    } else if (home() && online) {
        for (int i = 0; i < 4; ++i) {
            const Tile &tile = tiles[i];
            if (x >= tile.x && x < tile.x + TileWidth && y >= tile.y && y < tile.y + TileHeight) {
                selected = i;
                screen = Screen::Waiting;
                answer = "";
                status = "Asking Qwen...";
                page = nextPage = 0;
                lastUpdate = now;
                dirty = true;
                return tile.label;
            }
        }
    }
    return nullptr;
}

void Dashboard::tick(uint32_t now) {
    if (home() && online && now - lastUpdate > 10000) {
        online = false;
        dirty = true;
    } else if (screen == Screen::Waiting && now - lastUpdate > 100000) {
        answer = "Connection timed out. Check the USB cable and the laptop bridge.";
        screen = Screen::Reply;
        dirty = true;
    }
}

void Dashboard::draw(Arduino_GFX &display, bool touchReady) {
    display.fillScreen(RGB565_BLACK);
    if (home()) {
        label(display, Center, 49, 4, RGB565_WHITE, "ADHD");
        for (int i = 0; i < 4; ++i) {
            const Tile &tile = tiles[i];
            display.fillRoundRect(tile.x, tile.y, TileWidth, TileHeight, 22, Card);
            const int middle = tile.x + TileWidth / 2;
            label(display, middle, tile.y + 18, 2, tile.color, tile.label);
            const bool valid = online && values[i] >= 0;
            const String value = valid ? String(values[i]) + "%" : String("--");
            label(display, middle, tile.y + 45, 4, RGB565_WHITE, value);
            if (valid) {
                display.fillRect(tile.x + 20, tile.y + 91, 114 * values[i] / 100, 4, tile.color);
            }
        }
        const char *hint = touchReady ? "Tap for details" : "Touch offline";
        label(display, Center, 389, 2, Subtle, online ? hint : "Waiting for USB");
    } else {
        const Tile &tile = tiles[selected];
        label(display, Center, 55, 3, tile.color, tile.label);
        if (answer.length()) {
            nextPage = drawPage(display, answer, page);
        } else {
            label(display, Center, 221, 2, Subtle, status);
        }
        const char *hint = nextPage < answer.length() ? "Tap for more" : "Tap for home";
        label(display, Center, 389, 2, tile.color, screen == Screen::Waiting ? "Working..." : hint);
    }
    display.flush();
    dirty = false;
}
