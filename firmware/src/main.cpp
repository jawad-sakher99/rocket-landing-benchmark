#include <Arduino.h>

void setup() { Serial.begin(115200); }

void loop() {
  Serial.println("rocket esp32 alive");
  delay(1000);
}
