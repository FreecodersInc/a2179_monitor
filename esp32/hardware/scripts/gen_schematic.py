#!/usr/bin/env python3
"""Generate complete, ERC-clean KiCad 8/9 schematic for A2179 Classic ESP32 Handheld Rev 1.2."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

ROOT_UUID = "a2179b00-0000-4000-8000-000000000001"
OUT_SCH = Path(__file__).resolve().parent.parent / "handheld.kicad_sch"

_u_counter = 100


def next_uuid() -> str:
    global _u_counter
    _u_counter += 1
    return f"a2179c00-{_u_counter:04x}-4000-8000-{_u_counter:012x}"


def grid(val: float) -> float:
    return round(val / 2.54) * 2.54


def fmt(v: float) -> str:
    return f"{v:.2f}"


def make_box_symbol(
    lib_id: str,
    ref_prefix: str,
    default_val: str,
    left_pins: List[Tuple[str, str]],
    right_pins: List[Tuple[str, str]],
    half_w: float = 10.16,
) -> Tuple[str, Dict[str, Tuple[float, float, int]]]:
    n_rows = max(len(left_pins), len(right_pins), 1)
    half_h = grid(max(2.54, ((n_rows - 1) * 2.54) / 2.0 + 2.54))
    short_name = lib_id.split(":")[-1]
    pin_map: Dict[str, Tuple[float, float, int]] = {}

    lines = [
        f'\t\t(symbol "{lib_id}" (in_bom yes) (on_board yes)',
        f'\t\t\t(property "Reference" "{ref_prefix}" (at 0 {fmt(half_h + 2.54)} 0) (effects (font (size 1.27 1.27))))',
        f'\t\t\t(property "Value" "{default_val}" (at 0 {fmt(-half_h - 2.54)} 0) (effects (font (size 1.27 1.27))))',
        f'\t\t\t(property "Footprint" "" (at 0 0 0) (effects (font (size 1.27 1.27)) hide))',
        f'\t\t\t(property "Datasheet" "" (at 0 0 0) (effects (font (size 1.27 1.27)) hide))',
        f'\t\t\t(symbol "{short_name}_0_1"',
        f'\t\t\t\t(rectangle (start {fmt(-half_w)} {fmt(half_h)}) (end {fmt(half_w)} {fmt(-half_h)}) (stroke (width 0.254) (type default)) (fill (type background)))',
        f'\t\t\t)',
        f'\t\t\t(symbol "{short_name}_1_1"',
    ]

    top_l = grid(((len(left_pins) - 1) * 2.54) / 2.0) if left_pins else 0.0
    for i, (num, name) in enumerate(left_pins):
        py = round(top_l - i * 2.54, 2)
        px = round(-half_w - 2.54, 2)
        pin_map[num] = (px, py, 0)
        lines.append(
            f'\t\t\t\t(pin passive line (at {fmt(px)} {fmt(py)} 0) (length 2.54) '
            f'(name "{name}" (effects (font (size 1.016 1.016)))) '
            f'(number "{num}" (effects (font (size 1.016 1.016)))))'
        )

    top_r = grid(((len(right_pins) - 1) * 2.54) / 2.0) if right_pins else 0.0
    for i, (num, name) in enumerate(right_pins):
        py = round(top_r - i * 2.54, 2)
        px = round(half_w + 2.54, 2)
        pin_map[num] = (px, py, 180)
        lines.append(
            f'\t\t\t\t(pin passive line (at {fmt(px)} {fmt(py)} 180) (length 2.54) '
            f'(name "{name}" (effects (font (size 1.016 1.016)))) '
            f'(number "{num}" (effects (font (size 1.016 1.016)))))'
        )

    lines.append("\t\t\t)")
    lines.append("\t\t)")
    return "\n".join(lines), pin_map


def build_schematic() -> str:
    lib_defs: List[str] = []
    pin_maps: Dict[str, Dict[str, Tuple[float, float, int]]] = {}

    def add_lib(lib_id: str, ref_p: str, val: str, lp: List[Tuple[str, str]], rp: List[Tuple[str, str]], half_w: float = 10.16):
        s, pm = make_box_symbol(lib_id, ref_p, val, lp, rp, half_w)
        lib_defs.append(s)
        pin_maps[lib_id] = pm

    # 1. MCU: ESP32-WROVER-E
    add_lib(
        "Handheld:ESP32_WROVER_E", "U", "ESP32-WROVER-E",
        [
            ("2", "3V3"),
            ("3", "EN"),
            ("4", "IO36_ENC_A"),
            ("5", "IO39_ENC_B"),
            ("6", "IO34_GPS_RX"),
            ("7", "IO35_EXP"),
            ("8", "IO32_I2S_MCLK"),
            ("9", "IO33_IRQ_WAKE"),
            ("10", "IO25_GPS_TX"),
            ("11", "IO26_I2S_BCLK"),
            ("12", "IO27_I2S_LRCK"),
            ("13", "IO14_I2S_DIN"),
            ("16", "IO13_I2S_DOUT"),
            ("1", "GND"),
        ],
        [
            ("35", "IO1_TX0"),
            ("34", "IO3_RX0"),
            ("24", "IO2_EXP"),
            ("25", "IO0_BOOT"),
            ("26", "IO4_EPD_DC"),
            ("29", "IO5_EPD_CS"),
            ("23", "IO15_FL_CS"),
            ("30", "IO18_SCK"),
            ("31", "IO19_MISO"),
            ("37", "IO23_MOSI"),
            ("33", "IO21_SDA"),
            ("36", "IO22_SCL"),
            ("38", "GND_EP"),
        ],
        half_w=17.78,
    )

    # 2. Waveshare 2.9" E-Ink (SSD1680)
    add_lib(
        "Handheld:EPD_29", "U", "EPD_2.9in_SSD1680",
        [("1", "VCC"), ("2", "GND"), ("3", "DIN"), ("4", "CLK")],
        [("5", "CS"), ("6", "DC"), ("7", "RST"), ("8", "BUSY")],
        half_w=10.16,
    )

    # 3. W25Q128JV External SPI Flash
    add_lib(
        "Handheld:W25Q128JV", "U", "W25Q128JV_16MB",
        [("8", "VCC"), ("4", "GND"), ("3", "WP"), ("7", "HOLD")],
        [("1", "CS"), ("6", "CLK"), ("5", "DI"), ("2", "DO")],
        half_w=10.16,
    )

    # 4. INA219 Power Monitor
    add_lib(
        "Handheld:INA219", "U", "INA219_0x40",
        [("1", "VIN+"), ("2", "VIN-"), ("4", "VS"), ("3", "GND")],
        [("5", "SCL"), ("6", "SDA"), ("7", "A0"), ("8", "A1")],
        half_w=10.16,
    )

    # 5. BMP280 Pressure/Temp
    add_lib(
        "Handheld:BMP280", "U", "BMP280_0x76",
        [("8", "VDD"), ("6", "VDDIO"), ("1", "GND"), ("7", "GND2")],
        [("4", "SDI"), ("3", "SCK"), ("5", "SDO"), ("2", "CSB")],
        half_w=10.16,
    )

    # 6. LSM303AGR Accel + Mag
    add_lib(
        "Handheld:LSM303AGR", "U", "LSM303AGR_0x19_0x1E",
        [("9", "VDD"), ("10", "VDD_IO"), ("6", "GND"), ("8", "GND2")],
        [("4", "SDA"), ("1", "SCL"), ("2", "CS_XL"), ("3", "CS_MAG")],
        half_w=10.16,
    )

    # 7. PN532 NFC
    add_lib(
        "Handheld:PN532", "U", "PN532_NFC_0x24",
        [("1", "VDD"), ("2", "GND"), ("3", "I0"), ("4", "I1")],
        [("5", "SDA"), ("6", "SCL"), ("25", "IRQ")],
        half_w=10.16,
    )

    # 8. NEO-M8N GPS
    add_lib(
        "Handheld:NEO_M8N", "U", "NEO-M8N_GPS",
        [("23", "VCC"), ("10", "GND"), ("24", "GND2")],
        [("20", "TXD"), ("21", "RXD")],
        half_w=10.16,
    )

    # 9. MCP73831 LiPo Charger
    add_lib(
        "Handheld:MCP73831", "U", "MCP73831T-2ACI/OT",
        [("4", "VDD"), ("2", "VSS")],
        [("3", "VBAT"), ("5", "PROG"), ("1", "STAT")],
        half_w=10.16,
    )

    # 10. LSM6DSO Gyro/IMU (0x6A)
    add_lib(
        "Handheld:LSM6DSO", "U", "LSM6DSO_0x6A",
        [("8", "VDD"), ("5", "VDDIO"), ("6", "GND"), ("7", "GND2")],
        [("14", "SDA"), ("13", "SCL"), ("1", "SDO_SA0"), ("12", "CS"), ("4", "INT1")],
        half_w=10.16,
    )

    # 11. DS3231SN RTC (0x68)
    add_lib(
        "Handheld:DS3231", "U", "DS3231SN_0x68",
        [("2", "VCC"), ("14", "VBAT"), ("13", "GND")],
        [("15", "SDA"), ("16", "SCL"), ("3", "INT_SQW")],
        half_w=10.16,
    )

    # 12. SHT40 Humidity/Temp (0x44)
    add_lib(
        "Handheld:SHT40", "U", "SHT40_0x44",
        [("3", "VDD"), ("4", "VSS")],
        [("1", "SDA"), ("2", "SCL")],
        half_w=8.89,
    )

    # 13. DRV2605L Haptic Driver (0x5A)
    add_lib(
        "Handheld:DRV2605L", "U", "DRV2605L_0x5A",
        [("6", "VDD"), ("5", "EN"), ("8", "GND")],
        [("3", "SDA"), ("2", "SCL"), ("7", "OUT+"), ("9", "OUT-")],
        half_w=10.16,
    )

    # 14. TPS63020 Buck-Boost 3.3V
    add_lib(
        "Handheld:TPS63020", "U", "TPS63020DSJR",
        [("10", "VIN"), ("11", "VINA"), ("13", "EN"), ("12", "PS_SYNC"), ("14", "GND"), ("3", "PGND")],
        [("4", "L1"), ("5", "L2"), ("7", "VOUT"), ("8", "FB")],
        half_w=11.43,
    )

    # 15. CP2102N USB-UART Bridge
    add_lib(
        "Handheld:CP2102N", "U", "CP2102N-A02-GQFN24",
        [("8", "VBUS"), ("6", "VDD"), ("7", "REGIN"), ("3", "GND"), ("4", "D+"), ("5", "D-")],
        [("21", "TXD"), ("20", "RXD"), ("23", "DTR"), ("19", "RTS")],
        half_w=11.43,
    )

    # 16. USB-C Receptacle
    add_lib(
        "Handheld:USB_C", "J", "USB_C_Receptacle_16P",
        [("A4", "VBUS"), ("A1", "GND"), ("S1", "SHIELD")],
        [("A6", "DP"), ("A7", "DM"), ("A5", "CC1"), ("B5", "CC2")],
        half_w=10.16,
    )

    # 17. Power-gating MOSFETs & NPNs
    add_lib("Handheld:PMOS", "Q", "AO3401A", [("1", "G"), ("2", "S")], [("3", "D")], half_w=6.35)
    add_lib("Handheld:NMOS", "Q", "2N7002", [("1", "G"), ("2", "S")], [("3", "D")], half_w=6.35)
    add_lib("Handheld:NPN", "Q", "MMBT2222A", [("1", "B"), ("2", "E")], [("3", "C")], half_w=6.35)

    # 17b. MCP23017 I2C GPIO expander
    add_lib(
        "Handheld:MCP23017", "U", "MCP23017_0x20",
        [("9", "VDD"), ("10", "VSS"), ("12", "SCL"), ("13", "SDA"),
         ("15", "A0"), ("16", "A1"), ("17", "A2"), ("18", "RESET"),
         ("19", "INTB"), ("20", "INTA")],
        [("21", "GPA0"), ("22", "GPA1"), ("23", "GPA2"), ("24", "GPA3"),
         ("25", "GPA4"), ("26", "GPA5"), ("27", "GPA6"), ("28", "GPA7"),
         ("1", "GPB0"), ("2", "GPB1"), ("3", "GPB2"), ("4", "GPB3"),
         ("5", "GPB4"), ("6", "GPB5"), ("7", "GPB6"), ("8", "GPB7")],
        half_w=12.70,
    )

    # 17c. ES8388 I2S codec
    add_lib(
        "Handheld:ES8388", "U", "ES8388_0x22",
        [("1", "MCLK"), ("2", "DVDD"), ("3", "PVDD"), ("4", "DGND"),
         ("5", "SCLK"), ("6", "DSDIN"), ("7", "LRCK"), ("8", "ASDOUT"),
         ("26", "CE"), ("27", "CDATA"), ("28", "CCLK")],
        [("10", "DACVREF"), ("11", "LOUT"), ("12", "ROUT"), ("13", "HPGND"),
         ("16", "HPVDD"), ("17", "AVDD"), ("18", "AGND"), ("19", "ADCVREF"),
         ("20", "VMID"), ("21", "RIN2"), ("22", "LIN2"), ("23", "RIN1"), ("24", "LIN1")],
        half_w=12.70,
    )

    add_lib(
        "Handheld:AUDIO_JACK_TRS", "J", "Jack_3.5mm_TRS",
        [("1", "TIP"), ("2", "RING")],
        [("3", "SLEEVE")],
        half_w=7.62,
    )

    add_lib(
        "Handheld:CONN_2x8", "J", "EXP_2x8",
        [("1", "1"), ("3", "3"), ("5", "5"), ("7", "7"), ("9", "9"), ("11", "11"), ("13", "13"), ("15", "15")],
        [("2", "2"), ("4", "4"), ("6", "6"), ("8", "8"), ("10", "10"), ("12", "12"), ("14", "14"), ("16", "16")],
        half_w=7.62,
    )

    # 18. Passives & Connectors
    add_lib("Handheld:R", "R", "10k", [("1", "1")], [("2", "2")], half_w=5.08)
    add_lib("Handheld:C", "C", "100nF", [("1", "1")], [("2", "2")], half_w=5.08)
    add_lib("Handheld:L", "L", "1.5uH", [("1", "1")], [("2", "2")], half_w=5.08)
    add_lib("Handheld:LED", "D", "LED", [("1", "A")], [("2", "K")], half_w=5.08)
    add_lib("Handheld:BTN", "SW", "Tact_SW", [("1", "1")], [("2", "2")], half_w=5.08)
    add_lib("Handheld:EC11", "SW", "EC11_RotaryEncoder", [("A", "A"), ("B", "B"), ("C", "COM")], [("S1", "SW1"), ("S2", "SW2")], half_w=7.62)
    add_lib("Handheld:CONN2", "BT", "Conn_2P", [("1", "+")], [("2", "-")], half_w=6.35)
    add_lib("Handheld:MHOLE", "H", "MountingHole_M2.5", [("1", "GND")], [], half_w=5.08)

    body_items: List[str] = []

    def place(
        lib_id: str,
        ref: str,
        val: str,
        fp: str,
        x: float,
        y: float,
        nets: Dict[str, str],
        mpn: str = "",
        lcsc: str = "",
    ) -> None:
        sx, sy = grid(x), grid(y)
        uid = next_uuid()
        pm = pin_maps[lib_id]
        ys = [py for (_, py, _) in pm.values()]
        max_py = max(ys) if ys else 2.54
        min_py = min(ys) if ys else -2.54
        ref_y = sy - max_py - 5.08
        val_y = sy - min_py + 5.08

        lines = [
            f'\t(symbol (lib_id "{lib_id}") (at {fmt(sx)} {fmt(sy)} 0) (unit 1)',
            f'\t\t(exclude_from_sim no) (in_bom yes) (on_board yes) (dnp no)',
            f'\t\t(uuid "{uid}")',
            f'\t\t(property "Reference" "{ref}" (at {fmt(sx)} {fmt(ref_y)} 0) (effects (font (size 1.27 1.27))))',
            f'\t\t(property "Value" "{val}" (at {fmt(sx)} {fmt(val_y)} 0) (effects (font (size 1.27 1.27))))',
            f'\t\t(property "Footprint" "{fp}" (at {fmt(sx)} {fmt(sy)} 0) (effects (font (size 1.27 1.27)) hide))',
            f'\t\t(property "Datasheet" "~" (at {fmt(sx)} {fmt(sy)} 0) (effects (font (size 1.27 1.27)) hide))',
        ]
        if mpn:
            lines.append(f'\t\t(property "MPN" "{mpn}" (at {fmt(sx)} {fmt(sy)} 0) (effects (font (size 1.27 1.27)) hide))')
        if lcsc:
            lines.append(f'\t\t(property "LCSC" "{lcsc}" (at {fmt(sx)} {fmt(sy)} 0) (effects (font (size 1.27 1.27)) hide))')
        for pnum in pm.keys():
            lines.append(f'\t\t(pin "{pnum}" (uuid "{next_uuid()}"))')
        lines.append(
            f'\t\t(instances (project "handheld" (path "/{ROOT_UUID}" (reference "{ref}") (unit 1))))'
        )
        lines.append("\t)")
        body_items.append("\n".join(lines))

        for pnum, (px, py, ang) in pm.items():
            if pnum not in nets:
                raise ValueError(f"Unassigned pin {pnum} on {ref} ({lib_id})")
            net = nets[pnum]
            ex = round(sx + px, 2)
            ey = round(sy - py, 2)
            dx = -2.54 if ang == 0 else 2.54
            lx = round(ex + dx, 2)
            ly = ey
            lbl_ang = 180 if ang == 0 else 0
            just = "right" if ang == 0 else "left"
            body_items.append(
                f'\t(wire (pts (xy {fmt(ex)} {fmt(ey)}) (xy {fmt(lx)} {fmt(ly)})) '
                f'(stroke (width 0) (type default)) (uuid "{next_uuid()}"))'
            )
            body_items.append(
                f'\t(global_label "{net}" (shape bidirectional) (at {fmt(lx)} {fmt(ly)} {lbl_ang}) '
                f'(effects (font (size 1.016 1.016)) (justify {just})) (uuid "{next_uuid()}") '
                f'(property "Intersheetrefs" "$" (at {fmt(lx)} {fmt(ly)} 0) (effects (font (size 1.016 1.016)) hide)))'
            )

    # SECTION 1: MCU + EPD + FLASH
    place(
        "Handheld:ESP32_WROVER_E", "U1", "ESP32-WROVER-E", "Handheld:ESP32-WROVER-E",
        91.44, 76.20,
        {
            "2": "3V3_SYS", "3": "ESP_EN",
            "4": "ENC_A", "5": "ENC_B", "6": "GPS_RX", "7": "EXP_GPIO35",
            "8": "I2S_MCLK", "9": "IRQ_WAKE", "10": "GPS_TX",
            "11": "I2S_BCLK", "12": "I2S_LRCK", "13": "I2S_DIN",
            "16": "I2S_DOUT", "1": "GND",
            "35": "UART0_TX", "34": "UART0_RX", "24": "EXP_GPIO2", "25": "GPIO0",
            "26": "EPD_DC", "29": "EPD_CS", "23": "EXT_FLASH_CS",
            "30": "SPI_SCK", "31": "SPI_MISO", "37": "SPI_MOSI",
            "33": "I2C_SDA", "36": "I2C_SCL", "38": "GND",
        },
        mpn="ESP32-WROVER-E-N4R8", lcsc="C701342",
    )

    place(
        "Handheld:EPD_29", "U2", "EPD_2.9in_SSD1680", "Handheld:PinHeader_1x08_P2.54mm",
        182.88, 38.10,
        {"1": "3V3_AUX", "2": "GND", "3": "SPI_MOSI", "4": "SPI_SCK", "5": "EPD_CS", "6": "EPD_DC", "7": "EPD_RST", "8": "EPD_BUSY"},
        mpn="Waveshare-2.9in-EPD", lcsc="N/A",
    )

    place(
        "Handheld:W25Q128JV", "U3", "W25Q128JV_16MB", "Handheld:SOIC-8_5.23x5.23mm",
        182.88, 76.20,
        {"8": "3V3_SYS", "4": "GND", "3": "3V3_SYS", "7": "3V3_SYS", "1": "EXT_FLASH_CS", "6": "SPI_SCK", "5": "SPI_MOSI", "2": "SPI_MISO"},
        mpn="W25Q128JVSIQ", lcsc="C113767",
    )

    # SECTION 2: I2C0 SENSORS & PERIPHERALS
    place(
        "Handheld:INA219", "U4", "INA219_0x40", "Handheld:SOIC-8_3.9x4.9mm",
        182.88, 114.30,
        {"1": "VBAT_RAW", "2": "VBAT", "4": "3V3_SYS", "3": "GND", "5": "I2C_SCL", "6": "I2C_SDA", "7": "GND", "8": "GND"},
        mpn="INA219AIDR", lcsc="C87469",
    )

    place(
        "Handheld:BMP280", "U5", "BMP280_0x76", "Handheld:LGA-8_2.0x2.5mm",
        264.16, 38.10,
        {"8": "3V3_SENS", "6": "3V3_SENS", "1": "GND", "7": "GND", "4": "I2C_SENS_SDA", "3": "I2C_SENS_SCL", "5": "GND", "2": "3V3_SENS"},
        mpn="BMP280", lcsc="C83291",
    )

    place(
        "Handheld:LSM303AGR", "U6", "LSM303AGR_0x19_0x1E", "Handheld:LGA-12_2.0x2.0mm",
        264.16, 76.20,
        {"9": "3V3_SENS", "10": "3V3_SENS", "6": "GND", "8": "GND", "4": "I2C_SENS_SDA", "1": "I2C_SENS_SCL", "2": "3V3_SENS", "3": "3V3_SENS"},
        mpn="LSM303AGRTR", lcsc="C194885",
    )

    place(
        "Handheld:PN532", "U7", "PN532_NFC_0x24", "Handheld:QFN-40_6x6mm",
        264.16, 114.30,
        {"1": "3V3_SENS", "2": "GND", "3": "3V3_SENS", "4": "GND", "5": "I2C_SENS_SDA", "6": "I2C_SENS_SCL", "25": "IRQ_WAKE"},
        mpn="PN5321A3HN/C106", lcsc="C26576",
    )

    place(
        "Handheld:NEO_M8N", "U8", "NEO-M8N_GPS", "Handheld:UBLOX_NEO_M8N",
        264.16, 152.40,
        {"23": "3V3_AUX", "10": "GND", "24": "GND", "20": "GPS_RX", "21": "GPS_TX"},
        mpn="NEO-M8N-0", lcsc="C204340",
    )

    place(
        "Handheld:LSM6DSO", "U10", "LSM6DSO_0x6A", "Handheld:LGA-14_2.5x3.0mm",
        345.44, 38.10,
        {"8": "3V3_SENS", "5": "3V3_SENS", "6": "GND", "7": "GND", "14": "I2C_SENS_SDA", "13": "I2C_SENS_SCL", "1": "GND", "12": "3V3_SENS", "4": "IRQ_WAKE"},
        mpn="LSM6DSOTR", lcsc="C395089",
    )

    place(
        "Handheld:DS3231", "U11", "DS3231SN_0x68", "Handheld:SOIC-16W_7.5x10.3mm",
        345.44, 76.20,
        {"2": "3V3_SYS", "14": "VBAT_RTC", "13": "GND", "15": "I2C_SDA", "16": "I2C_SCL", "3": "IRQ_WAKE"},
        mpn="DS3231SN#", lcsc="C9055",
    )

    place(
        "Handheld:CONN2", "BT2", "CR1220_3V_RTC", "Handheld:BatteryHolder_CR1220",
        416.56, 76.20,
        {"1": "VBAT_RTC", "2": "GND"},
        mpn="BS-1220-2", lcsc="C70377",
    )

    place(
        "Handheld:SHT40", "U12", "SHT40_0x44", "Handheld:DFN-4_1.5x1.5mm",
        345.44, 114.30,
        {"3": "3V3_SENS", "4": "GND", "1": "I2C_SENS_SDA", "2": "I2C_SENS_SCL"},
        mpn="SHT40-AD1B-R2", lcsc="C2761797",
    )

    place(
        "Handheld:DRV2605L", "U13", "DRV2605L_0x5A", "Handheld:VSSOP-10_3x3mm",
        345.44, 152.40,
        {"6": "3V3_AUX", "5": "3V3_AUX", "8": "GND", "3": "I2C_AUX_SDA", "2": "I2C_AUX_SCL", "7": "HAPTIC_P", "9": "HAPTIC_N"},
        mpn="DRV2605LDGSR", lcsc="C527464",
    )

    place(
        "Handheld:CONN2", "M1", "LRA_ERM_Motor", "Handheld:SolderPad_2P",
        416.56, 152.40,
        {"1": "HAPTIC_P", "2": "HAPTIC_N"},
        mpn="VG1040003D", lcsc="C2845368",
    )

    # SECTION 3: USB-C + CP2102N + AUTO-RESET
    place(
        "Handheld:USB_C", "J1", "USB_C_Receptacle_16P", "Handheld:USB_C_Receptacle_16P",
        50.80, 165.10,
        {"A4": "VBUS_5V", "A1": "GND", "S1": "GND", "A6": "USB_DP", "A7": "USB_DM", "A5": "USB_CC1", "B5": "USB_CC2"},
        mpn="TYPE-C-31-M-12", lcsc="C165948",
    )
    place("Handheld:R", "R3", "5.1k", "Handheld:R_0603", 50.80, 195.58, {"1": "USB_CC1", "2": "GND"}, mpn="RC0603FR-075K1L", lcsc="C23186")
    place("Handheld:R", "R4", "5.1k", "Handheld:R_0603", 50.80, 210.82, {"1": "USB_CC2", "2": "GND"}, mpn="RC0603FR-075K1L", lcsc="C23186")

    place(
        "Handheld:CP2102N", "U15", "CP2102N-A02-GQFN24", "Handheld:QFN-24_4x4mm",
        116.84, 165.10,
        {
            "8": "VBUS_5V", "6": "3V3_SYS", "7": "3V3_SYS", "3": "GND",
            "4": "USB_DP", "5": "USB_DM",
            "21": "UART0_RX", "20": "UART0_TX", "23": "USB_DTR", "19": "USB_RTS",
        },
        mpn="CP2102N-A02-GQFN24", lcsc="C964632",
    )
    place("Handheld:R", "R5", "10k", "Handheld:R_0603", 167.64, 160.02, {"1": "USB_RTS", "2": "AR_Q5_B"}, mpn="RC0603FR-0710KL", lcsc="C25804")
    place("Handheld:NPN", "Q5", "MMBT2222A", "Handheld:SOT-23", 198.12, 160.02, {"1": "AR_Q5_B", "2": "USB_DTR", "3": "ESP_EN"}, mpn="MMBT2222A", lcsc="C8512")
    place("Handheld:R", "R6", "10k", "Handheld:R_0603", 167.64, 180.34, {"1": "USB_DTR", "2": "AR_Q6_B"}, mpn="RC0603FR-0710KL", lcsc="C25804")
    place("Handheld:NPN", "Q6", "MMBT2222A", "Handheld:SOT-23", 198.12, 180.34, {"1": "AR_Q6_B", "2": "USB_RTS", "3": "GPIO0"}, mpn="MMBT2222A", lcsc="C8512")
    place("Handheld:R", "R7", "10k", "Handheld:R_0603", 198.12, 198.12, {"1": "3V3_SYS", "2": "GPIO0"}, mpn="RC0603FR-0710KL", lcsc="C25804")

    # SECTION 4: CHARGER + SHUNT + BUCK-BOOST
    place(
        "Handheld:MCP73831", "U9", "MCP73831T-2ACI/OT", "Handheld:SOT-23-5",
        50.80, 254.00,
        {"4": "VBUS_5V", "2": "GND", "3": "VBAT_RAW", "5": "CHG_PROG", "1": "CHG_STAT"},
        mpn="MCP73831T-2ACI/OT", lcsc="C424093",
    )
    place("Handheld:R", "R8", "2.0k", "Handheld:R_0603", 50.80, 279.40, {"1": "CHG_PROG", "2": "GND"}, mpn="RC0603FR-072KL", lcsc="C22975")
    place("Handheld:R", "R9", "1.0k", "Handheld:R_0603", 96.52, 279.40, {"1": "VBUS_5V", "2": "CHG_LED_A"}, mpn="RC0603FR-071KL", lcsc="C21190")
    place("Handheld:LED", "D2", "LED_Amber_CHG", "Handheld:LED_0603", 129.54, 279.40, {"1": "CHG_LED_A", "2": "CHG_STAT"}, mpn="19-217/A2C-BH1J2/3T", lcsc="C72038")

    place("Handheld:CONN2", "BT1", "LiPo_3.7V_2000mAh", "Handheld:JST_PH_2P", 104.14, 254.00, {"1": "VBAT_RAW", "2": "GND"}, mpn="S2B-PH-SM4-TB", lcsc="C295747")
    place("Handheld:R", "R10", "0.1R_1%_1W", "Handheld:R_2512", 149.86, 254.00, {"1": "VBAT_RAW", "2": "VBAT"}, mpn="RL2512FK-070R1L", lcsc="C25455")

    place(
        "Handheld:TPS63020", "U14", "TPS63020DSJR", "Handheld:VSON-14_3x4mm",
        213.36, 254.00,
        {
            "10": "VBAT", "11": "VBAT", "13": "VBAT", "12": "VBAT", "14": "GND", "3": "GND",
            "4": "SW_L1", "5": "SW_L2", "7": "3V3_SYS", "8": "TPS_FB",
        },
        mpn="TPS63020DSJR", lcsc="C15483",
    )
    place("Handheld:L", "L1", "1.5uH_3.5A", "Handheld:L_4x4mm", 266.70, 243.84, {"1": "SW_L1", "2": "SW_L2"}, mpn="SWPA4020S1R5NT", lcsc="C381038")
    place("Handheld:R", "R11", "1.0M", "Handheld:R_0603", 266.70, 261.62, {"1": "3V3_SYS", "2": "TPS_FB"}, mpn="RC0603FR-071ML", lcsc="C22935")
    place("Handheld:R", "R12", "180k", "Handheld:R_0603", 266.70, 276.86, {"1": "TPS_FB", "2": "GND"}, mpn="RC0603FR-07180KL", lcsc="C22829")

    # SECTION 5: POWER GATING SWITCHES
    place("Handheld:PMOS", "Q1", "AO3401A_3V3_SENS", "Handheld:SOT-23", 332.74, 236.22, {"1": "GATE_SENS", "2": "3V3_SYS", "3": "3V3_SENS"}, mpn="AO3401A", lcsc="C15127")
    place("Handheld:R", "R13", "100k", "Handheld:R_0603", 332.74, 254.00, {"1": "3V3_SYS", "2": "GATE_SENS"}, mpn="RC0603FR-07100KL", lcsc="C25803")
    place("Handheld:NMOS", "Q3", "2N7002", "Handheld:SOT-23", 373.38, 236.22, {"1": "PWR_EN_SENS_NFC", "2": "GND", "3": "GATE_SENS"}, mpn="2N7002", lcsc="C8545")
    place("Handheld:R", "R14", "100k", "Handheld:R_0603", 373.38, 254.00, {"1": "PWR_EN_SENS_NFC", "2": "GND"}, mpn="RC0603FR-07100KL", lcsc="C25803")

    place("Handheld:PMOS", "Q2", "AO3401A_3V3_AUX", "Handheld:SOT-23", 434.34, 236.22, {"1": "GATE_AUX", "2": "3V3_SYS", "3": "3V3_AUX"}, mpn="AO3401A", lcsc="C15127")
    place("Handheld:R", "R15", "100k", "Handheld:R_0603", 434.34, 254.00, {"1": "3V3_SYS", "2": "GATE_AUX"}, mpn="RC0603FR-07100KL", lcsc="C25803")
    place("Handheld:NMOS", "Q4", "2N7002", "Handheld:SOT-23", 474.98, 236.22, {"1": "PWR_EN_GPS_EPD", "2": "GND", "3": "GATE_AUX"}, mpn="2N7002", lcsc="C8545")
    place("Handheld:R", "R16", "100k", "Handheld:R_0603", 474.98, 254.00, {"1": "PWR_EN_GPS_EPD", "2": "GND"}, mpn="RC0603FR-07100KL", lcsc="C25803")

    # SECTION 6: I2C PULL-UPS ON 3V3_SYS + BSS138 ISOLATORS FOR 3V3_SENS & 3V3_AUX, EN RC, CS/BTN/ENC PULL-UPS, UI, LED
    place("Handheld:R", "R1", "4.7k", "Handheld:R_0603", 434.34, 38.10, {"1": "3V3_SYS", "2": "I2C_SDA"}, mpn="RC0603FR-074K7L", lcsc="C23162")
    place("Handheld:R", "R2", "4.7k", "Handheld:R_0603", 434.34, 53.34, {"1": "3V3_SYS", "2": "I2C_SCL"}, mpn="RC0603FR-074K7L", lcsc="C23162")

    # BSS138 pass-FET I2C isolation for switched 3V3_SENS domain (prevents ESD back-powering when 3V3_SENS is off)
    place("Handheld:NMOS", "Q7", "BSS138", "Handheld:SOT-23", 513.08, 38.10, {"1": "3V3_SENS", "2": "I2C_SENS_SDA", "3": "I2C_SDA"}, mpn="BSS138", lcsc="C78284")
    place("Handheld:NMOS", "Q8", "BSS138", "Handheld:SOT-23", 513.08, 53.34, {"1": "3V3_SENS", "2": "I2C_SENS_SCL", "3": "I2C_SCL"}, mpn="BSS138", lcsc="C78284")
    place("Handheld:R", "R28", "10k", "Handheld:R_0603", 548.64, 38.10, {"1": "3V3_SENS", "2": "I2C_SENS_SDA"}, mpn="RC0603FR-0710KL", lcsc="C25804")
    place("Handheld:R", "R29", "10k", "Handheld:R_0603", 548.64, 53.34, {"1": "3V3_SENS", "2": "I2C_SENS_SCL"}, mpn="RC0603FR-0710KL", lcsc="C25804")

    # BSS138 pass-FET I2C isolation for switched 3V3_AUX domain (DRV2605L)
    place("Handheld:NMOS", "Q9", "BSS138", "Handheld:SOT-23", 513.08, 236.22, {"1": "3V3_AUX", "2": "I2C_AUX_SDA", "3": "I2C_SDA"}, mpn="BSS138", lcsc="C78284")
    place("Handheld:NMOS", "Q10", "BSS138", "Handheld:SOT-23", 513.08, 254.00, {"1": "3V3_AUX", "2": "I2C_AUX_SCL", "3": "I2C_SCL"}, mpn="BSS138", lcsc="C78284")
    place("Handheld:R", "R30", "10k", "Handheld:R_0603", 548.64, 236.22, {"1": "3V3_AUX", "2": "I2C_AUX_SDA"}, mpn="RC0603FR-0710KL", lcsc="C25804")
    place("Handheld:R", "R31", "10k", "Handheld:R_0603", 548.64, 254.00, {"1": "3V3_AUX", "2": "I2C_AUX_SCL"}, mpn="RC0603FR-0710KL", lcsc="C25804")

    place("Handheld:R", "R17", "10k", "Handheld:R_0603", 434.34, 106.68, {"1": "3V3_SYS", "2": "ESP_EN"}, mpn="RC0603FR-0710KL", lcsc="C25804")
    place("Handheld:C", "C23", "1uF", "Handheld:C_0603", 434.34, 121.92, {"1": "ESP_EN", "2": "GND"}, mpn="CL10A105KB8NNNC", lcsc="C15849")

    place("Handheld:R", "R18", "10k", "Handheld:R_0603", 477.52, 38.10, {"1": "3V3_SYS", "2": "EPD_CS"}, mpn="RC0603FR-0710KL", lcsc="C25804")
    place("Handheld:R", "R19", "10k", "Handheld:R_0603", 477.52, 53.34, {"1": "3V3_SYS", "2": "EXT_FLASH_CS"}, mpn="RC0603FR-0710KL", lcsc="C25804")

    place("Handheld:R", "R25", "220R", "Handheld:R_0603", 477.52, 76.20, {"1": "LED_STATUS", "2": "LED_STAT_A"}, mpn="RC0603FR-07220RL", lcsc="C22962")
    place("Handheld:LED", "D1", "LED_Green_STAT", "Handheld:LED_0603", 513.08, 76.20, {"1": "LED_STAT_A", "2": "GND"}, mpn="19-217/GHC-YR1S2/3T", lcsc="C72043")

    place("Handheld:BTN", "SW2", "BTN_Back", "Handheld:SW_Tact_6x6mm", 477.52, 106.68, {"1": "BTN_BACK", "2": "GND"}, mpn="TS-1187A-B-A-B", lcsc="C318884")
    place("Handheld:R", "R20", "10k", "Handheld:R_0603", 513.08, 106.68, {"1": "3V3_SYS", "2": "BTN_BACK"}, mpn="RC0603FR-0710KL", lcsc="C25804")
    place("Handheld:C", "C24", "100nF", "Handheld:C_0603", 548.64, 106.68, {"1": "BTN_BACK", "2": "GND"}, mpn="CL10B104KB8NNNC", lcsc="C14663")

    place("Handheld:BTN", "SW3", "BTN_Action", "Handheld:SW_Tact_6x6mm", 477.52, 129.54, {"1": "BTN_ACTION", "2": "GND"}, mpn="TS-1187A-B-A-B", lcsc="C318884")
    place("Handheld:R", "R21", "10k", "Handheld:R_0603", 513.08, 129.54, {"1": "3V3_SYS", "2": "BTN_ACTION"}, mpn="RC0603FR-0710KL", lcsc="C25804")
    place("Handheld:C", "C25", "100nF", "Handheld:C_0603", 548.64, 129.54, {"1": "BTN_ACTION", "2": "GND"}, mpn="CL10B104KB8NNNC", lcsc="C14663")

    place(
        "Handheld:EC11", "SW1", "EC11_RotaryEncoder", "Handheld:RotaryEncoder_EC11",
        477.52, 165.10,
        {"A": "ENC_A", "B": "ENC_B", "C": "GND", "S1": "ENC_SW", "S2": "GND"},
        mpn="EC11E15244G1", lcsc="C470667",
    )
    place("Handheld:R", "R22", "10k", "Handheld:R_0603", 523.24, 152.40, {"1": "3V3_SYS", "2": "ENC_A"}, mpn="RC0603FR-0710KL", lcsc="C25804")
    place("Handheld:C", "C26", "100nF", "Handheld:C_0603", 556.26, 152.40, {"1": "ENC_A", "2": "GND"}, mpn="CL10B104KB8NNNC", lcsc="C14663")
    place("Handheld:R", "R23", "10k", "Handheld:R_0603", 523.24, 167.64, {"1": "3V3_SYS", "2": "ENC_B"}, mpn="RC0603FR-0710KL", lcsc="C25804")
    place("Handheld:C", "C27", "100nF", "Handheld:C_0603", 556.26, 167.64, {"1": "ENC_B", "2": "GND"}, mpn="CL10B104KB8NNNC", lcsc="C14663")
    place("Handheld:R", "R24", "10k", "Handheld:R_0603", 523.24, 182.88, {"1": "3V3_SYS", "2": "ENC_SW"}, mpn="RC0603FR-0710KL", lcsc="C25804")


    # SECTION 6b: MCP23017 expander, ES8388 codec, tape jack, expansion header
    place(
        "Handheld:MCP23017", "U16", "MCP23017_0x20", "Handheld:SSOP-28_5.3x10.2mm",
        416.56, 190.50,
        {
            "9": "3V3_SYS", "10": "GND",
            "12": "I2C_SCL", "13": "I2C_SDA",
            "15": "GND", "16": "GND", "17": "GND", "18": "3V3_SYS",
            "19": "IRQ_WAKE", "20": "IRQ_WAKE",
            "21": "BTN_BACK", "22": "BTN_ACTION", "23": "ENC_SW", "24": "LED_STATUS",
            "25": "EPD_RST", "26": "EPD_BUSY", "27": "PWR_EN_SENS_NFC", "28": "PWR_EN_GPS_EPD",
            "1": "EXP_GPB0", "2": "EXP_GPB1", "3": "EXP_GPB2", "4": "EXP_GPB3",
            "5": "EXP_GPB4", "6": "EXP_GPB5", "7": "EXP_GPB6", "8": "EXP_GPB7",
        },
        mpn="MCP23017-E/SS", lcsc="C506653",
    )
    place("Handheld:C", "C28", "100nF", "Handheld:C_0603", 416.56, 215.90, {"1": "3V3_SYS", "2": "GND"}, mpn="CL10B104KB8NNNC", lcsc="C14663")
    place("Handheld:R", "R26", "10k", "Handheld:R_0603", 452.12, 215.90, {"1": "3V3_SYS", "2": "IRQ_WAKE"}, mpn="RC0603FR-0710KL", lcsc="C25804")
    place("Handheld:R", "R27", "10k", "Handheld:R_0603", 487.68, 215.90, {"1": "3V3_AUX", "2": "EPD_RST"}, mpn="RC0603FR-0710KL", lcsc="C25804")

    place(
        "Handheld:ES8388", "U17", "ES8388_0x22", "Handheld:QFN-28_4x4mm",
        416.56, 292.10,
        {
            "1": "I2S_MCLK", "2": "3V3_SYS", "3": "3V3_SYS", "4": "GND",
            "5": "I2S_BCLK", "6": "I2S_DOUT", "7": "I2S_LRCK", "8": "I2S_DIN",
            "26": "3V3_SYS", "27": "I2C_SDA", "28": "I2C_SCL",
            "10": "CODEC_DACVREF", "11": "CODEC_LOUT", "12": "CODEC_ROUT",
            "13": "GND", "16": "3V3_SYS", "17": "3V3_SYS", "18": "GND",
            "19": "CODEC_ADCVREF", "20": "CODEC_VMID",
            "21": "GND", "22": "GND", "23": "CODEC_RIN1", "24": "CODEC_LIN1",
        },
        mpn="ES8388", lcsc="C365737",
    )
    place("Handheld:C", "C29", "100nF", "Handheld:C_0603", 365.76, 317.50, {"1": "3V3_SYS", "2": "GND"}, mpn="CL10B104KB8NNNC", lcsc="C14663")
    place("Handheld:C", "C30", "100nF", "Handheld:C_0603", 391.16, 317.50, {"1": "3V3_SYS", "2": "GND"}, mpn="CL10B104KB8NNNC", lcsc="C14663")
    place("Handheld:C", "C31", "1uF", "Handheld:C_0603", 416.56, 317.50, {"1": "CODEC_DACVREF", "2": "GND"}, mpn="CL10A105KB8NNNC", lcsc="C15849")
    place("Handheld:C", "C32", "1uF", "Handheld:C_0603", 441.96, 317.50, {"1": "CODEC_ADCVREF", "2": "GND"}, mpn="CL10A105KB8NNNC", lcsc="C15849")
    place("Handheld:C", "C33", "10uF", "Handheld:C_0805", 467.36, 317.50, {"1": "CODEC_VMID", "2": "GND"}, mpn="CL21A106KAYNNNE", lcsc="C15850")
    place("Handheld:C", "C34", "10uF", "Handheld:C_0805", 492.76, 317.50, {"1": "CODEC_LOUT", "2": "TAPE_OUT_L"}, mpn="CL21A106KAYNNNE", lcsc="C15850")
    place("Handheld:C", "C35", "1uF", "Handheld:C_0603", 518.16, 317.50, {"1": "TAPE_IN_L", "2": "CODEC_LIN1"}, mpn="CL10A105KB8NNNC", lcsc="C15849")
    place("Handheld:C", "C36", "10uF", "Handheld:C_0805", 543.56, 317.50, {"1": "CODEC_ROUT", "2": "TAPE_OUT_R"}, mpn="CL21A106KAYNNNE", lcsc="C15850")
    place("Handheld:C", "C37", "1uF", "Handheld:C_0603", 568.96, 317.50, {"1": "TAPE_IN_R", "2": "CODEC_RIN1"}, mpn="CL10A105KB8NNNC", lcsc="C15849")

    place(
        "Handheld:AUDIO_JACK_TRS", "J2", "Jack_3.5mm_TRS_OUT",
        "Handheld:Jack_3.5mm_TRS",
        518.16, 292.10,
        {"1": "TAPE_OUT_L", "2": "TAPE_OUT_R", "3": "GND"},
        mpn="PJ-320B", lcsc="C431535",
    )
    place(
        "Handheld:AUDIO_JACK_TRS", "J4", "Jack_3.5mm_TRS_IN",
        "Handheld:Jack_3.5mm_TRS",
        558.80, 292.10,
        {"1": "TAPE_IN_L", "2": "TAPE_IN_R", "3": "GND"},
        mpn="PJ-320B", lcsc="C431535",
    )

    place(
        "Handheld:CONN_2x8", "J3", "EXP_2x8",
        "Handheld:PinHeader_2x08_P2.54mm",
        558.80, 198.12,
        {
            "1": "3V3_SYS", "2": "GND",
            "3": "I2C_SDA", "4": "I2C_SCL",
            "5": "EXP_GPIO2", "6": "EXP_GPIO35",
            "7": "EXP_GPB0", "8": "EXP_GPB1",
            "9": "EXP_GPB2", "10": "EXP_GPB3",
            "11": "EXP_GPB4", "12": "EXP_GPB5",
            "13": "EXP_GPB6", "14": "EXP_GPB7",
            "15": "3V3_SYS", "16": "GND",
        },
        mpn="2x8_P2.54", lcsc="N/A",
    )

    # SECTION 7: DECOUPLING CAPS (100nF PER IC: C1-C15) + BULK CAPS (C16-C22)
    decoupling = [
        ("C1", "100nF", "3V3_SYS"),
        ("C2", "100nF", "3V3_AUX"),
        ("C3", "100nF", "3V3_SYS"),
        ("C4", "100nF", "3V3_SYS"),
        ("C5", "100nF", "3V3_SENS"),
        ("C6", "100nF", "3V3_SENS"),
        ("C7", "100nF", "3V3_SENS"),
        ("C8", "100nF", "3V3_AUX"),
        ("C9", "100nF", "VBUS_5V"),
        ("C10", "100nF", "3V3_SENS"),
        ("C11", "100nF", "3V3_SYS"),
        ("C12", "100nF", "3V3_SENS"),
        ("C13", "100nF", "3V3_AUX"),
        ("C14", "100nF", "VBAT"),
        ("C15", "100nF", "3V3_SYS"),
    ]
    for idx, (ref, val, rail) in enumerate(decoupling):
        col = idx % 8
        row = idx // 8
        place(
            "Handheld:C", ref, val, "Handheld:C_0603",
            50.80 + col * 38.10, 314.96 + row * 17.78,
            {"1": rail, "2": "GND"},
            mpn="CL10B104KB8NNNC", lcsc="C14663",
        )

    bulk = [
        ("C16", "10uF", "VBUS_5V", "Handheld:C_0805", "CL21A106KAYNNNE", "C15850"),
        ("C17", "10uF", "VBAT_RAW", "Handheld:C_0805", "CL21A106KAYNNNE", "C15850"),
        ("C18", "10uF", "VBAT", "Handheld:C_0805", "CL21A106KAYNNNE", "C15850"),
        ("C19", "22uF", "3V3_SYS", "Handheld:C_0805", "CL21A226MAQNNNE", "C45783"),
        ("C20", "22uF", "3V3_SYS", "Handheld:C_0805", "CL21A226MAQNNNE", "C45783"),
        ("C21", "10uF", "3V3_SENS", "Handheld:C_0805", "CL21A106KAYNNNE", "C15850"),
        ("C22", "10uF", "3V3_AUX", "Handheld:C_0805", "CL21A106KAYNNNE", "C15850"),
    ]
    for idx, (ref, val, rail, fp, mpn, lcsc) in enumerate(bulk):
        place(
            "Handheld:C", ref, val, fp,
            50.80 + idx * 38.10, 355.60,
            {"1": rail, "2": "GND"},
            mpn=mpn, lcsc=lcsc,
        )

    for idx in range(4):
        place(
            "Handheld:MHOLE", f"H{idx+1}", "MountingHole_M2.5", "Handheld:MountingHole_2.7mm_M2.5_Pad",
            365.76 + idx * 27.94, 355.60,
            {"1": "GND"},
            mpn="M2.5_NPTH_PAD", lcsc="N/A",
        )

    header = f"""(kicad_sch
\t(version 20231120)
\t(generator "eeschema")
\t(generator_version "8.0")
\t(uuid "{ROOT_UUID}")
\t(paper "A2")
\t(title_block
\t\t(title "A2179 Classic ESP32 Handheld Rev 1")
\t\t(date "2026-12-27")
\t\t(rev "1.2")
\t\t(comment 1 "Full schematic: ESP32-WROVER-E, 2.9in EPD, W25Q128JV, INA219+0.1R shunt, BMP280, LSM303AGR, PN532, NEO-M8N, LSM6DSO, DS3231, SHT40, DRV2605L")
\t\t(comment 2 "Power: USB-C + 5.1k CC + CP2102N auto-reset + MCP73831 + TPS63020 + AO3401A/2N7002 3V3_SENS & 3V3_AUX rails + 100nF per IC")
\t)
\t(lib_symbols
{chr(10).join(lib_defs)}
\t)
{chr(10).join(body_items)}
\t(sheet_instances
\t\t(path "/" (page "1"))
\t)
)
"""
    return header


if __name__ == "__main__":
    OUT_SCH.write_text(build_schematic(), encoding="utf-8")
    print(f"Wrote {OUT_SCH} ({OUT_SCH.stat().st_size} bytes)")
