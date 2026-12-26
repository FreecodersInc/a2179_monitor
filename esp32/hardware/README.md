# Schematic and PCB foundation

This folder is the board layer for the classic ESP32 blink hello experiment.

QEMU runs the firmware. Wokwi shows the virtual board and the LED (`esp32/diagram.json`). KiCad is the schematic and the PCB routing.

| File | Role |
| --- | --- |
| `blink_hello.kicad_pro` | KiCad project. Open this file. |
| `blink_hello.kicad_sch` | Schematic foundation. The intended circuit is a classic ESP32, an LED on GPIO 2, and a 220 ohm resistor. |
| `blink_hello.kicad_pcb` | Board foundation. Routing starts from this board after the schematic has the parts. |

The schematic and the board are intentionally empty of symbols and tracks. They are the project files the later schematic and routing steps fill in. They do not replace the Wokwi diagram.

## Open by hand

```bash
kicad esp32/hardware/blink_hello.kicad_pro
```

Or from KiCad: File, Open Project, then `esp32/hardware/blink_hello.kicad_pro`.
