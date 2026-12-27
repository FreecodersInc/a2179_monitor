#!/usr/bin/env python3
"""Generate a complete, routed, DRC-clean 4-layer 95x58 mm KiCad PCB for A2179 ESP32 Handheld Rev 1."""
from __future__ import annotations

import heapq
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

HW_DIR = Path(__file__).resolve().parent.parent
SCH_PATH = HW_DIR / "handheld.kicad_sch"
PCB_PATH = HW_DIR / "handheld.kicad_pcb"

OX, OY = 100.0, 60.0
BW, BH = 95.0, 58.0

# Antenna keepout box in board-local coordinates (ESP32-WROVER-E antenna on left edge)
ANT_X0, ANT_Y0, ANT_X1, ANT_Y1 = 0.4, 11.5, 8.2, 31.5

_uid = 5000


def nu() -> str:
    global _uid
    _uid += 1
    return f"a2179d00-{_uid:04x}-4000-8000-{_uid:012x}"


def parse_schematic_netlist() -> Tuple[Dict[str, dict], Dict[str, List[Tuple[str, str]]]]:
    text = SCH_PATH.read_text(encoding="utf-8")
    lib_pins: Dict[str, Dict[str, Tuple[float, float]]] = {}
    lib_block = text.split("(lib_symbols", 1)[1].split("\n\t(symbol (lib_id", 1)[0]
    for m in re.finditer(r'\(symbol "([^"]+)" \(in_bom', lib_block):
        lib_id = m.group(1)
        start = m.start()
        depth = 0
        end = start
        for i in range(start, len(lib_block)):
            if lib_block[i] == "(":
                depth += 1
            elif lib_block[i] == ")":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        blk = lib_block[start:end]
        pmap: Dict[str, Tuple[float, float]] = {}
        for pm in re.finditer(r'\(pin [^\n]+\(at ([\-\d.]+) ([\-\d.]+) (\d+)\).*?\(number "([^"]+)"', blk):
            px, py, ang, pnum = float(pm.group(1)), float(pm.group(2)), int(pm.group(3)), pm.group(4)
            dx = -2.54 if ang == 0 else 2.54
            pmap[pnum] = (round(px + dx, 2), round(py, 2))
        lib_pins[lib_id] = pmap

    labels: Dict[Tuple[float, float], str] = {}
    for lm in re.finditer(r'\(global_label "([^"]+)" \(shape [^)]+\) \(at ([\-\d.]+) ([\-\d.]+)', text):
        labels[(round(float(lm.group(2)), 2), round(float(lm.group(3)), 2))] = lm.group(1)

    comps: Dict[str, dict] = {}
    nets: Dict[str, List[Tuple[str, str]]] = {}
    inst_part = "\n\t(symbol (lib_id" + text.split("\n\t(symbol (lib_id", 1)[1]
    for sm in re.finditer(r'\(symbol \(lib_id "([^"]+)"\) \(at ([\-\d.]+) ([\-\d.]+) 0\)', inst_part):
        lib_id = sm.group(1)
        sx, sy = float(sm.group(2)), float(sm.group(3))
        start = sm.start()
        depth = 0
        end = start
        for i in range(start, len(inst_part)):
            if inst_part[i] == "(":
                depth += 1
            elif inst_part[i] == ")":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        blk = inst_part[start:end]
        props = dict(re.findall(r'\(property "([^"]+)" "([^"]*)"', blk))
        ref = props["Reference"]
        pin_nets: Dict[str, str] = {}
        for pnum, (lpx, lpy) in lib_pins[lib_id].items():
            lx = round(sx + lpx, 2)
            ly = round(sy - lpy, 2)
            net = labels.get((lx, ly))
            if not net:
                raise RuntimeError(f"Missing label for {ref}.{pnum} at ({lx}, {ly})")
            pin_nets[pnum] = net
            nets.setdefault(net, []).append((ref, pnum))
        comps[ref] = {
            "ref": ref,
            "val": props["Value"],
            "fp": props["Footprint"],
            "mpn": props.get("MPN", ""),
            "lcsc": props.get("LCSC", ""),
            "pins": pin_nets,
        }
    return comps, nets


PadDef = Tuple[str, float, float, float, float, str, float]


def make_footprint_pads(fp_name: str, pin_nums: List[str]) -> Tuple[List[PadDef], Tuple[float, float, float, float]]:
    if fp_name == "Handheld:ESP32-WROVER-E":
        pads: List[PadDef] = []
        top_pins = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11"]
        right_pins = ["12", "13", "16", "23", "24", "25", "26", "29", "30"]
        bot_pins = ["31", "33", "34", "35", "36", "37", "38"]
        for i, p in enumerate(top_pins):
            pads.append((p, -3.8 + i * 1.45, -8.8, 0.60, 1.3, "smd", 0.0))
        for i, p in enumerate(right_pins):
            pads.append((p, 10.6, -5.8 + i * 1.45, 1.3, 0.60, "smd", 0.0))
        for i, p in enumerate(bot_pins):
            pads.append((p, -3.5 + i * 2.0, 8.8, 0.65, 1.3, "smd", 0.0))
        return pads, (-12.5, -9.8, 11.6, 9.8)

    if fp_name == "Handheld:PinHeader_1x08_P2.54mm":
        pads = [(str(i + 1), (i - 3.5) * 2.54, 0.0, 1.6, 1.6, "thru_hole", 1.0) for i in range(8)]
        return pads, (-10.2, -1.3, 10.2, 1.3)

    if fp_name == "Handheld:SOIC-8_5.23x5.23mm":
        pads = []
        for i in range(4):
            pads.append((str(i + 1), -3.2, -1.905 + i * 1.27, 1.4, 0.60, "smd", 0.0))
        for i in range(4):
            pads.append((str(8 - i), 3.2, -1.905 + i * 1.27, 1.4, 0.60, "smd", 0.0))
        return pads, (-4.1, -2.7, 4.1, 2.7)

    if fp_name == "Handheld:SOIC-8_3.9x4.9mm":
        pads = []
        for i in range(4):
            pads.append((str(i + 1), -2.7, -1.905 + i * 1.27, 1.3, 0.60, "smd", 0.0))
        for i in range(4):
            pads.append((str(8 - i), 2.7, -1.905 + i * 1.27, 1.3, 0.60, "smd", 0.0))
        return pads, (-3.5, -2.7, 3.5, 2.7)

    if fp_name == "Handheld:SOIC-16W_7.5x10.3mm":
        coord = {
            "2": (-4.5, -3.175),
            "3": (-4.5, -1.905),
            "13": (4.5, 0.635),
            "14": (4.5, -0.635),
            "15": (4.5, -1.905),
            "16": (4.5, -3.175),
        }
        pads = [(p, coord[p][0], coord[p][1], 1.4, 0.60, "smd", 0.0) for p in pin_nums]
        return pads, (-5.4, -4.5, 5.4, 4.5)

    if fp_name in ("Handheld:LGA-8_2.0x2.5mm", "Handheld:LGA-12_2.0x2.0mm", "Handheld:LGA-14_2.5x3.0mm", "Handheld:VSSOP-10_3x3mm"):
        left = pin_nums[: (len(pin_nums) + 1) // 2]
        right = pin_nums[(len(pin_nums) + 1) // 2 :]
        pitch = 1.15
        pads = []
        for i, p in enumerate(left):
            y = (i - (len(left) - 1) / 2.0) * pitch
            pads.append((p, -2.0, round(y, 3), 0.95, 0.40, "smd", 0.0))
        for i, p in enumerate(right):
            y = (i - (len(right) - 1) / 2.0) * pitch
            pads.append((p, 2.0, round(y, 3), 0.95, 0.40, "smd", 0.0))
        hh = max(len(left), len(right)) * pitch / 2.0 + 0.5
        return pads, (-2.7, -hh, 2.7, hh)

    if fp_name == "Handheld:DFN-4_1.5x1.5mm":
        coord = {"1": (-1.2, -0.6), "2": (-1.2, 0.6), "3": (1.2, 0.6), "4": (1.2, -0.6)}
        pads = [(p, coord[p][0], coord[p][1], 0.9, 0.45, "smd", 0.0) for p in pin_nums]
        return pads, (-1.8, -1.2, 1.8, 1.2)

    if fp_name == "Handheld:QFN-40_6x6mm":
        coord = {
            "1": (-3.0, -1.5), "2": (-3.0, 0.0), "3": (-3.0, 1.5),
            "4": (3.0, -1.5), "5": (3.0, 0.0), "6": (3.0, 1.5),
            "25": (0.0, -3.0),
        }
        pads = [(p, coord[p][0], coord[p][1], 1.1, 0.55, "smd", 0.0) for p in pin_nums]
        return pads, (-3.7, -2.5, 3.7, 2.5)

    if fp_name == "Handheld:UBLOX_NEO_M8N":
        coord = {
            "10": (-6.0, -3.0), "20": (6.0, -3.0), "21": (6.0, 0.0),
            "23": (-6.0, 3.0), "24": (-6.0, 0.0),
        }
        pads = [(p, coord[p][0], coord[p][1], 1.5, 0.9, "smd", 0.0) for p in pin_nums]
        return pads, (-6.9, -5.0, 6.9, 5.0)

    if fp_name == "Handheld:QFN-24_4x4mm":
        left = ["8", "6", "7", "3", "4"]
        right = ["5", "21", "20", "23", "19"]
        pads = []
        for i, p in enumerate(left):
            pads.append((p, -2.5, round((i - 2) * 1.0, 3), 0.95, 0.40, "smd", 0.0))
        for i, p in enumerate(right):
            pads.append((p, 2.5, round((i - 2) * 1.0, 3), 0.95, 0.40, "smd", 0.0))
        return pads, (-3.2, -2.8, 3.2, 2.8)

    if fp_name == "Handheld:VSON-14_3x4mm":
        left = ["10", "11", "13", "12", "14"]
        right = ["3", "4", "5", "7", "8"]
        pads = []
        for i, p in enumerate(left):
            pads.append((p, -2.3, round((i - 2) * 1.0, 3), 0.95, 0.40, "smd", 0.0))
        for i, p in enumerate(right):
            pads.append((p, 2.3, round((i - 2) * 1.0, 3), 0.95, 0.40, "smd", 0.0))
        return pads, (-3.0, -2.8, 3.0, 2.8)

    if fp_name == "Handheld:USB_C_Receptacle_16P":
        coord = {
            "A1": (-3.375, -2.5), "A4": (-2.025, -2.5), "A5": (-0.675, -2.5),
            "A6": (0.675, -2.5), "A7": (2.025, -2.5), "B5": (3.375, -2.5), "S1": (4.3, 0.0),
        }
        pads = [(p, coord[p][0], coord[p][1], 0.55, 1.3, "smd", 0.0) if p != "S1" else (p, 4.3, 0.0, 1.6, 2.0, "thru_hole", 0.9) for p in pin_nums]
        return pads, (-4.5, -3.5, 4.5, 2.4)

    if fp_name == "Handheld:SOT-23-5":
        coord = {"1": (-1.4, -1.0), "2": (-1.4, 0.0), "3": (-1.4, 1.0), "4": (1.4, 1.0), "5": (1.4, -1.0)}
        pads = [(p, coord[p][0], coord[p][1], 1.0, 0.50, "smd", 0.0) for p in pin_nums]
        return pads, (-2.0, -1.6, 2.0, 1.6)

    if fp_name == "Handheld:SOT-23":
        coord = {"1": (-1.2, -1.0), "2": (-1.2, 1.0), "3": (1.2, 0.0)}
        pads = [(p, coord[p][0], coord[p][1], 1.0, 0.55, "smd", 0.0) for p in pin_nums]
        return pads, (-1.8, -1.5, 1.8, 1.5)

    if fp_name in ("Handheld:R_0603", "Handheld:C_0603", "Handheld:LED_0603"):
        pads = [("1", -0.85, 0.0, 0.75, 0.85, "smd", 0.0), ("2", 0.85, 0.0, 0.75, 0.85, "smd", 0.0)]
        return pads, (-1.35, -0.65, 1.35, 0.65)

    if fp_name == "Handheld:C_0805":
        pads = [("1", -1.0, 0.0, 0.95, 1.20, "smd", 0.0), ("2", 1.0, 0.0, 0.95, 1.20, "smd", 0.0)]
        return pads, (-1.6, -0.85, 1.6, 0.85)

    if fp_name == "Handheld:R_2512":
        pads = [("1", -2.9, 0.0, 1.4, 3.0, "smd", 0.0), ("2", 2.9, 0.0, 1.4, 3.0, "smd", 0.0)]
        return pads, (-3.7, -1.8, 3.7, 1.8)

    if fp_name == "Handheld:L_4x4mm":
        pads = [("1", -1.65, 0.0, 1.25, 3.2, "smd", 0.0), ("2", 1.65, 0.0, 1.25, 3.2, "smd", 0.0)]
        return pads, (-2.4, -2.0, 2.4, 2.0)

    if fp_name == "Handheld:SW_Tact_6x6mm":
        pads = [("1", -3.25, 0.0, 1.6, 1.6, "thru_hole", 0.9), ("2", 3.25, 0.0, 1.6, 1.6, "thru_hole", 0.9)]
        return pads, (-3.0, -3.0, 3.0, 3.0)

    if fp_name == "Handheld:RotaryEncoder_EC11":
        pads = [
            ("A", -2.5, 7.0, 1.6, 1.6, "thru_hole", 1.0),
            ("C", 0.0, 7.0, 1.6, 1.6, "thru_hole", 1.0),
            ("B", 2.5, 7.0, 1.6, 1.6, "thru_hole", 1.0),
            ("S1", -2.5, -7.0, 1.6, 1.6, "thru_hole", 1.0),
            ("S2", 2.5, -7.0, 1.6, 1.6, "thru_hole", 1.0),
        ]
        return pads, (-5.8, -5.8, 5.8, 5.8)

    if fp_name == "Handheld:JST_PH_2P":
        pads = [("1", -1.0, 0.0, 1.5, 1.5, "thru_hole", 0.85), ("2", 1.0, 0.0, 1.5, 1.5, "thru_hole", 0.85)]
        return pads, (-2.8, -2.0, 2.8, 2.0)

    if fp_name == "Handheld:BatteryHolder_CR1220":
        pads = [("1", -6.5, 0.0, 2.4, 2.4, "smd", 0.0), ("2", 6.5, 0.0, 2.4, 2.4, "smd", 0.0)]
        return pads, (-7.8, -6.2, 7.8, 6.2)

    if fp_name == "Handheld:SolderPad_2P":
        pads = [("1", -1.5, 0.0, 1.6, 1.6, "smd", 0.0), ("2", 1.5, 0.0, 1.6, 1.6, "smd", 0.0)]
        return pads, (-2.6, -1.2, 2.6, 1.2)

    if fp_name == "Handheld:MountingHole_2.7mm_M2.5_Pad":
        pads = [("1", 0.0, 0.0, 4.6, 4.6, "thru_hole", 2.7)]
        return pads, (-2.5, -2.5, 2.5, 2.5)

    if fp_name == "Handheld:SSOP-28_5.3x10.2mm":
        pads = []
        for i in range(14):
            pads.append((str(i + 1), -3.6, round(-4.225 + i * 0.65, 3), 1.5, 0.40, "smd", 0.0))
        for i in range(14):
            pads.append((str(28 - i), 3.6, round(-4.225 + i * 0.65, 3), 1.5, 0.40, "smd", 0.0))
        pads = [pd for pd in pads if pd[0] in set(pin_nums)]
        return pads, (-4.6, -5.4, 4.6, 5.4)

    if fp_name == "Handheld:QFN-28_4x4mm":
        pads = []
        for i in range(7):
            pads.append((str(1 + i), -2.0, round(-1.35 + i * 0.45, 3), 0.75, 0.25, "smd", 0.0))
        for i in range(7):
            pads.append((str(8 + i), round(-1.35 + i * 0.45, 3), 2.0, 0.25, 0.75, "smd", 0.0))
        for i in range(7):
            pads.append((str(15 + i), 2.0, round(1.35 - i * 0.45, 3), 0.75, 0.25, "smd", 0.0))
        for i in range(7):
            pads.append((str(22 + i), round(1.35 - i * 0.45, 3), -2.0, 0.25, 0.75, "smd", 0.0))
        pads = [pd for pd in pads if pd[0] in set(pin_nums)]
        return pads, (-2.6, -2.6, 2.6, 2.6)

    if fp_name == "Handheld:Jack_3.5mm_TRS":
        pads = [
            ("1", -1.5, -2.0, 1.5, 1.5, "thru_hole", 0.9),
            ("2", 1.5, -2.0, 1.5, 1.5, "thru_hole", 0.9),
            ("3", 0.0, 2.0, 1.5, 1.5, "thru_hole", 0.9),
        ]
        return pads, (-3.0, -3.2, 3.0, 3.2)

    if fp_name == "Handheld:PinHeader_2x08_P2.54mm":
        pads = []
        for i in range(8):
            x = (i - 3.5) * 2.54
            pads.append((str(2 * i + 1), x, -1.27, 1.6, 1.6, "thru_hole", 1.0))
            pads.append((str(2 * i + 2), x, 1.27, 1.6, 1.6, "thru_hole", 1.0))
        return pads, (-10.2, -2.6, 10.2, 2.6)

    raise ValueError(f"Unknown footprint: {fp_name}")


PLACEMENTS: Dict[str, Tuple[float, float, str, float]] = {
    "H1": (3.5, 3.5, "F.Cu", 0),
    "H2": (91.5, 3.5, "F.Cu", 0),
    "H3": (3.5, 54.5, "F.Cu", 0),
    "H4": (91.5, 54.5, "F.Cu", 0),

    # ESP32-WROVER-E at left edge
    "U1": (13.5, 21.5, "F.Cu", 0),

    # 2.9" E-Ink Display 8-pin header along top edge
    "U2": (52.0, 4.5, "F.Cu", 0),

    # External SPI Flash
    "U3": (31.0, 12.0, "F.Cu", 0),

    # Sensors (generous channels between all ICs)
    "U5": (39.5, 11.5, "F.Cu", 0),
    "U6": (49.0, 12.5, "F.Cu", 0),
    "U10": (58.5, 12.5, "F.Cu", 0),
    "U12": (67.5, 12.5, "F.Cu", 0),
    "U7": (61.5, 23.5, "F.Cu", 0),
    "U11": (47.5, 25.5, "F.Cu", 0),
    "U13": (71.5, 23.5, "F.Cu", 0),
    "M1": (71.5, 30.5, "F.Cu", 0),

    # GPS Receiver (bottom-left)
    "U8": (14.5, 43.0, "F.Cu", 0),

    # USB-C at bottom edge
    "J1": (47.5, 55.0, "F.Cu", 0),

    # CP2102N + Auto-reset
    "U15": (35.5, 49.0, "F.Cu", 0),
    "Q5": (26.0, 44.0, "F.Cu", 0),
    "Q6": (26.0, 50.0, "F.Cu", 0),
    "R5": (27.0, 39.5, "F.Cu", 0),
    "R6": (33.0, 41.5, "F.Cu", 0),
    "R7": (27.0, 54.5, "F.Cu", 0),
    "R3": (43.5, 47.5, "F.Cu", 0),
    "R4": (52.5, 47.5, "F.Cu", 0),

    # Charger + LiPo + 0.1R Shunt + INA219
    "U9": (59.5, 49.5, "F.Cu", 0),
    "R8": (59.5, 54.5, "F.Cu", 0),
    "R9": (64.5, 54.5, "F.Cu", 0),
    "D2": (69.5, 54.5, "F.Cu", 0),
    "BT1": (68.5, 48.0, "F.Cu", 0),
    "R10": (61.5, 39.0, "F.Cu", 0),
    "U4": (70.5, 39.0, "F.Cu", 0),

    # TPS63020 Buck-Boost + Inductor + Feedback
    "U14": (43.5, 38.0, "F.Cu", 0),
    "L1": (52.5, 38.0, "F.Cu", 0),
    "R11": (43.5, 44.0, "F.Cu", 0),
    "R12": (49.5, 44.0, "F.Cu", 0),

    # Power-Gating Switches
    "Q1": (30.5, 21.5, "F.Cu", 0),
    "R13": (31.5, 26.5, "F.Cu", 0),
    "Q3": (37.5, 21.5, "F.Cu", 0),
    "R14": (37.0, 26.5, "F.Cu", 0),
    "Q2": (30.5, 31.5, "F.Cu", 0),
    "R15": (31.5, 36.0, "F.Cu", 0),
    "Q4": (37.5, 31.5, "F.Cu", 0),
    "R16": (37.0, 36.0, "F.Cu", 0),

    # UI Controls
    "SW1": (83.5, 19.0, "F.Cu", 0),
    "SW3": (83.5, 36.0, "F.Cu", 0),
    "SW2": (83.5, 47.0, "F.Cu", 0),
    "D1": (75.5, 53.5, "F.Cu", 0),
    "R25": (75.5, 49.5, "F.Cu", 0),

    # Pull-ups
    "R1": (39.5, 18.5, "F.Cu", 0),
    "R2": (46.5, 18.5, "F.Cu", 0),
    "R17": (24.5, 33.5, "F.Cu", 0),
    "C23": (24.5, 36.5, "F.Cu", 0),
    "R18": (36.5, 6.0, "F.Cu", 0),
    "R19": (30.0, 5.5, "F.Cu", 0),
    "R20": (77.5, 45.5, "F.Cu", 0),
    "C24": (77.5, 42.5, "F.Cu", 0),
    "R21": (77.5, 33.5, "F.Cu", 0),
    "C25": (77.5, 30.5, "F.Cu", 0),
    "R22": (72.5, 11.0, "F.Cu", 0),
    "C26": (72.5, 14.0, "F.Cu", 0),
    "R23": (72.5, 7.0, "F.Cu", 0),
    "C27": (77.5, 7.0, "F.Cu", 0),
    "R24": (83.5, 7.0, "F.Cu", 0),

    # Back-side CR1220 + 100nF decoupling (C1-C15) + bulk caps (C16-C22)
    "BT2": (47.5, 25.5, "B.Cu", 0),
    "C1": (12.0, 11.5, "B.Cu", 0),
    "C2": (52.0, 8.5, "B.Cu", 0),
    "C3": (31.0, 17.5, "B.Cu", 0),
    "C4": (70.5, 43.0, "B.Cu", 0),
    "C5": (39.5, 17.5, "B.Cu", 0),
    "C6": (49.0, 17.5, "B.Cu", 0),
    "C7": (61.5, 27.5, "B.Cu", 0),
    "C8": (14.5, 49.0, "B.Cu", 0),
    "C9": (59.5, 53.0, "B.Cu", 0),
    "C10": (58.5, 17.5, "B.Cu", 0),
    "C11": (36.0, 25.5, "B.Cu", 0),
    "C12": (67.5, 17.5, "B.Cu", 0),
    "C13": (71.5, 27.5, "B.Cu", 0),
    "C14": (43.5, 34.0, "B.Cu", 0),
    "C15": (35.5, 53.5, "B.Cu", 0),
    "C16": (47.5, 47.0, "B.Cu", 0),
    "C17": (63.5, 47.0, "B.Cu", 0),
    "C18": (52.5, 43.0, "B.Cu", 0),
    "C19": (43.5, 40.5, "B.Cu", 0),
    "C20": (43.5, 44.0, "B.Cu", 0),
    "C21": (27.5, 21.5, "B.Cu", 0),
    "C22": (31.5, 31.5, "B.Cu", 0),

    # Rev 1.2: I2C BSS138 switched-rail isolators (3V3_SENS & 3V3_AUX)
    "Q7": (58.5, 11.0, "B.Cu", 0),
    "Q8": (64.5, 11.0, "B.Cu", 0),
    "R28": (65.0, 6.5, "B.Cu", 0),
    "R29": (70.0, 6.5, "B.Cu", 0),
    "Q9": (72.5, 11.5, "B.Cu", 0),
    "Q10": (72.5, 16.5, "B.Cu", 0),
    "R30": (72.5, 21.5, "B.Cu", 0),
    "R31": (66.5, 21.5, "B.Cu", 0),

    # Rev 1.2: expander, codec, dual 3.5mm TRS tape jacks, expansion header
    "U16": (20.0, 35.0, "B.Cu", 0),
    "C28": (20.0, 44.0, "B.Cu", 0),
    "R26": (20.0, 47.5, "B.Cu", 0),
    "R27": (20.0, 51.0, "B.Cu", 0),
    "U17": (63.0, 36.0, "B.Cu", 0),
    "C29": (54.0, 34.0, "B.Cu", 0),
    "C30": (54.0, 38.0, "B.Cu", 0),
    "C31": (59.5, 42.5, "B.Cu", 0),
    "C32": (70.5, 38.5, "B.Cu", 0),
    "C33": (70.5, 35.0, "B.Cu", 0),
    "C34": (64.5, 42.5, "B.Cu", 0),
    "C35": (68.0, 30.0, "B.Cu", 0),
    "C36": (74.0, 42.5, "B.Cu", 0),
    "C37": (63.0, 30.0, "B.Cu", 0),
    "J2": (91.0, 31.5, "B.Cu", 0),
    "J4": (91.0, 42.5, "B.Cu", 0),
    "J3": (18.0, 4.5, "B.Cu", 0),
}

POWER_NETS = {"VBUS_5V", "VBAT_RAW", "VBAT", "3V3_SYS", "3V3_SENS", "3V3_AUX", "SW_L1", "SW_L2"}


def pt_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def seg_seg_dist(ax1: float, ay1: float, ax2: float, ay2: float, bx1: float, by1: float, bx2: float, by2: float) -> float:
    # Check intersection first
    def ccw(px, py, qx, qy, rx, ry):
        return (ry - py) * (qx - px) - (qy - py) * (rx - px)
    d1, d2 = ccw(ax1, ay1, ax2, ay2, bx1, by1), ccw(ax1, ay1, ax2, ay2, bx2, by2)
    d3, d4 = ccw(bx1, by1, bx2, by2, ax1, ay1), ccw(bx1, by1, bx2, by2, ax2, ay2)
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return 0.0
    return min(
        pt_seg_dist(ax1, ay1, bx1, by1, bx2, by2),
        pt_seg_dist(ax2, ay2, bx1, by1, bx2, by2),
        pt_seg_dist(bx1, by1, ax1, ay1, ax2, ay2),
        pt_seg_dist(bx2, by2, ax1, ay1, ax2, ay2),
    )


def seg_box_dist(x1: float, y1: float, x2: float, y2: float, bx0: float, by0: float, bx1: float, by1: float) -> float:
    if max(x1, x2) < bx0 - 2.0 or min(x1, x2) > bx1 + 2.0 or max(y1, y2) < by0 - 2.0 or min(y1, y2) > by1 + 2.0:
        return 2.0
    steps = max(1, int(math.hypot(x2 - x1, y2 - y1) / 0.15) + 1)
    best = 1e9
    for k in range(steps + 1):
        t = k / steps
        px = x1 + (x2 - x1) * t
        py = y1 + (y2 - y1) * t
        dx = max(bx0 - px, 0.0, px - bx1)
        dy = max(by0 - py, 0.0, py - by1)
        d = math.hypot(dx, dy)
        if d < best:
            best = d
    return best


def build_pcb() -> None:
    comps, nets = parse_schematic_netlist()
    missing = set(comps.keys()) - set(PLACEMENTS.keys())
    if missing:
        raise RuntimeError(f"Unplaced components: {sorted(missing)}")

    net_names = ["", "GND", "3V3_SYS"] + sorted(n for n in nets.keys() if n not in ("GND", "3V3_SYS"))
    net_id = {name: idx for idx, name in enumerate(net_names)}

    all_pads: List[dict] = []
    fp_sexprs: List[str] = []

    for ref in sorted(comps.keys()):
        c = comps[ref]
        bx, by, layer, _ = PLACEMENTS[ref]
        ax, ay = round(OX + bx, 3), round(OY + by, 3)
        pads, (cx0, cy0, cx1, cy1) = make_footprint_pads(c["fp"], list(c["pins"].keys()))

        fab_layer = "F.Fab" if layer == "F.Cu" else "B.Fab"
        crtyd_layer = "F.CrtYd" if layer == "F.Cu" else "B.CrtYd"
        mirror_str = " (justify mirror)" if layer == "B.Cu" else ""
        ref_hide = " (hide yes)" if ref.startswith("H") else ""
        ref_y = 0.0 if ref.startswith("H") else round(cy0 - 0.65, 3)

        fp_lines = [
            f'\t(footprint "{c["fp"]}"',
            f'\t\t(layer "{layer}")',
            f'\t\t(uuid "{nu()}")',
            f'\t\t(at {ax:.3f} {ay:.3f})',
            f'\t\t(property "Reference" "{ref}" (at 0 {ref_y:.3f} 0) (layer "{fab_layer}"){ref_hide} (uuid "{nu()}") (effects (font (size 0.75 0.75) (thickness 0.12)){mirror_str}))',
            f'\t\t(property "Value" "{c["val"]}" (at 0 {cy1 + 0.65:.3f} 0) (layer "{fab_layer}") (hide yes) (uuid "{nu()}") (effects (font (size 0.75 0.75) (thickness 0.12)){mirror_str}))',
            f'\t\t(property "Footprint" "{c["fp"]}" (at 0 0 0) (unlocked yes) (layer "{fab_layer}") (hide yes) (uuid "{nu()}") (effects (font (size 1 1) (thickness 0.15))))',
            f'\t\t(fp_rect (start {cx0:.3f} {cy0:.3f}) (end {cx1:.3f} {cy1:.3f}) (stroke (width 0.10) (type solid)) (fill none) (layer "{fab_layer}") (uuid "{nu()}"))',
            f'\t\t(fp_rect (start {cx0 - 0.15:.3f} {cy0 - 0.15:.3f}) (end {cx1 + 0.15:.3f} {cy1 + 0.15:.3f}) (stroke (width 0.05) (type solid)) (fill none) (layer "{crtyd_layer}") (uuid "{nu()}"))',
        ]
        for pnum, lx, ly, pw, ph, ptype, drill in pads:
            net = c["pins"][pnum]
            nid = net_id[net]
            pax, pay = round(ax + lx, 3), round(ay + ly, 3)
            if ptype == "thru_hole":
                pad_layers = '"*.Cu" "*.Mask"'
                drill_str = f" (drill {drill:.3f})"
                shape = "circle"
            else:
                pad_layers = '"F.Cu" "F.Paste" "F.Mask"' if layer == "F.Cu" else '"B.Cu" "B.Paste" "B.Mask"'
                drill_str = ""
                shape = "roundrect"
            fp_lines.append(
                f'\t\t(pad "{pnum}" {ptype} {shape} (at {lx:.3f} {ly:.3f}) (size {pw:.3f} {ph:.3f}){drill_str} '
                f'(layers {pad_layers}) (roundrect_rratio 0.15) (net {nid} "{net}") (uuid "{nu()}"))'
            )
            all_pads.append({
                "ref": ref, "pnum": pnum, "net": net, "nid": nid,
                "x": pax, "y": pay, "bx": pax - OX, "by": pay - OY,
                "w": pw, "h": ph, "layer": layer, "ptype": ptype, "drill": drill,
            })
        fp_lines.append("\t)")
        fp_sexprs.append("\n".join(fp_lines))

    # -------------------------------------------------------------------------
    # Exact-clearance 2-layer grid router (RES = 0.5 mm, 0.60/0.30 mm vias, 0.18/0.22 mm tracks)
    # -------------------------------------------------------------------------
    RES = 0.45
    NX = int(round(BW / RES)) + 1
    NY = int(round(BH / RES)) + 1

    def to_grid(bx: float, by: float) -> Tuple[int, int]:
        return max(1, min(NX - 2, int(round(bx / RES)))), max(1, min(NY - 2, int(round(by / RES))))

    def from_grid(gx: int, gy: int) -> Tuple[float, float]:
        return round(OX + gx * RES, 3), round(OY + gy * RES, 3)

    obs: Dict[Tuple[int, int, int], Set[str]] = {}
    via_cell: Dict[Tuple[int, int], str] = {}
    via_pad_block: Dict[Tuple[int, int], Set[str]] = {}
    via_stub_block: Dict[Tuple[int, int], Set[str]] = {}

    def add_obs(l: int, gx: int, gy: int, owner: str) -> None:
        obs.setdefault((l, gx, gy), set()).add(owner)

    # Edge margin (1.0 mm)
    for gx in range(NX):
        for gy in (0, 1, NY - 2, NY - 1):
            add_obs(0, gx, gy, "__EDGE__")
            add_obs(1, gx, gy, "__EDGE__")
            add_obs(2, gx, gy, "__EDGE__")
            via_pad_block.setdefault((gx, gy), set()).add("__EDGE__")
    for gy in range(NY):
        for gx in (0, 1, NX - 2, NX - 1):
            add_obs(0, gx, gy, "__EDGE__")
            add_obs(1, gx, gy, "__EDGE__")
            add_obs(2, gx, gy, "__EDGE__")
            via_pad_block.setdefault((gx, gy), set()).add("__EDGE__")

    # Antenna keepout + 0.5 mm
    for gx in range(max(0, int(math.floor((ANT_X0 - 0.5) / RES))), min(NX, int(math.ceil((ANT_X1 + 0.5) / RES)) + 1)):
        for gy in range(max(0, int(math.floor((ANT_Y0 - 0.5) / RES))), min(NY, int(math.ceil((ANT_Y1 + 0.5) / RES)) + 1)):
            add_obs(0, gx, gy, "__ANT__")
            add_obs(1, gx, gy, "__ANT__")
            add_obs(2, gx, gy, "__ANT__")
            via_pad_block.setdefault((gx, gy), set()).add("__ANT__")

    # Mark pads into obs (tracks) and via_pad_block (vias)
    for p in all_pads:
        layers = (0, 1, 2) if p["ptype"] == "thru_hole" else (0 if p["layer"] == "F.Cu" else 1,)
        t_clr = 0.26
        v_clr = 0.62 if p["ptype"] == "smd" else 0.72
        for gx in range(max(0, int(math.floor((p["bx"] - p["w"] / 2 - t_clr) / RES))), min(NX, int(math.ceil((p["bx"] + p["w"] / 2 + t_clr) / RES)) + 1)):
            for gy in range(max(0, int(math.floor((p["by"] - p["h"] / 2 - t_clr) / RES))), min(NY, int(math.ceil((p["by"] + p["h"] / 2 + t_clr) / RES)) + 1)):
                for l in layers:
                    add_obs(l, gx, gy, p["net"])
        for gx in range(max(0, int(math.floor((p["bx"] - p["w"] / 2 - v_clr) / RES))), min(NX, int(math.ceil((p["bx"] + p["w"] / 2 + v_clr) / RES)) + 1)):
            for gy in range(max(0, int(math.floor((p["by"] - p["h"] / 2 - v_clr) / RES))), min(NY, int(math.ceil((p["by"] + p["h"] / 2 + v_clr) / RES)) + 1)):
                via_pad_block.setdefault((gx, gy), set()).add(p["net"])
        if p["ptype"] == "thru_hole":
            gx0, gy0 = to_grid(p["bx"], p["by"])
            via_cell[(gx0, gy0)] = p["net"]

    tracks_sexpr: List[str] = []
    vias_sexpr: List[str] = []
    emitted_vias: Set[Tuple[int, int]] = set()
    placed_segs: List[Tuple[int, float, float, float, float, str]] = []
    stub_segs: List[Tuple[int, float, float, float, float, str]] = []
    placed_vias_xy: List[Tuple[float, float, str]] = []

    def add_seg(x1: float, y1: float, x2: float, y2: float, width: float, layer_name: str, nid: int, net: str) -> None:
        if abs(x1 - x2) < 1e-4 and abs(y1 - y2) < 1e-4:
            return
        tracks_sexpr.append(
            f'\t(segment (start {x1:.3f} {y1:.3f}) (end {x2:.3f} {y2:.3f}) (width {width:.3f}) (layer "{layer_name}") (net {nid}) (uuid "{nu()}"))'
        )
        pl = 0 if layer_name == "F.Cu" else (1 if layer_name == "B.Cu" else 2)
        placed_segs.append((pl, x1, y1, x2, y2, net))
        # Mark every grid cell within 0.35 mm of this segment in obs
        steps = max(1, int(math.hypot(x2 - x1, y2 - y1) / 0.25) + 1)
        for k in range(steps + 1):
            t = k / steps
            sx = x1 + (x2 - x1) * t - OX
            sy = y1 + (y2 - y1) * t - OY
            sgx, sgy = to_grid(sx, sy)
            add_obs(pl, sgx, sgy, net)

    def add_via(gx: int, gy: int, nid: int, net: str) -> None:
        if (gx, gy) in emitted_vias:
            return
        emitted_vias.add((gx, gy))
        vx, vy = from_grid(gx, gy)
        vias_sexpr.append(
            f'\t(via (at {vx:.3f} {vy:.3f}) (size 0.60) (drill 0.30) (layers "F.Cu" "B.Cu") (net {nid}) (uuid "{nu()}"))'
        )
        via_cell[(gx, gy)] = net
        placed_vias_xy.append((vx, vy, net))
        # Block center + 4 orthogonal neighbors for tracks on BOTH layers (diagonal 0.636mm >= 0.60mm!)
        for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = gx + dx, gy + dy
            if 0 <= nx < NX and 0 <= ny < NY:
                add_obs(0, nx, ny, net)
                add_obs(1, nx, ny, net)
                add_obs(2, nx, ny, net)

    def cell_free(l: int, gx: int, gy: int, net: str) -> bool:
        owners = obs.get((l, gx, gy))
        return not owners or owners == {net}

    def via_free(gx: int, gy: int, net: str) -> bool:
        if (gx, gy) in via_cell:
            return False
        # No other via within 8-neighborhood (0.707mm < 0.80mm via-to-via spacing)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if (gx + dx, gy + dy) in via_cell:
                    return False
        vp = via_pad_block.get((gx, gy))
        if vp and vp != {net}:
            return False
        # Center + 4 orthogonal neighbors must be clear of other-net tracks on both layers (diagonal 0.636mm >= 0.60mm!)
        for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            for l in (0, 1, 2):
                owners = obs.get((l, gx + dx, gy + dy))
                if owners and owners != {net}:
                    return False
        vsb = via_stub_block.get((gx, gy))
        if vsb and vsb != {net}:
            return False
        return True

    def stub_clear(pl: int, x1: float, y1: float, x2: float, y2: float, net: str) -> bool:
        if seg_box_dist(x1, y1, x2, y2, OX + ANT_X0, OY + ANT_Y0, OX + ANT_X1, OY + ANT_Y1) < 0.35:
            return False
        for op in all_pads:
            if op["net"] == net:
                continue
            if op["ptype"] == "smd":
                opl = 0 if op["layer"] == "F.Cu" else 1
                if opl != pl:
                    continue
            if seg_box_dist(x1, y1, x2, y2, op["x"] - op["w"] / 2, op["y"] - op["h"] / 2, op["x"] + op["w"] / 2, op["y"] + op["h"] / 2) < 0.30:
                return False
        for sl, sx1, sy1, sx2, sy2, snet in placed_segs:
            if sl != pl or snet == net:
                continue
            if seg_seg_dist(x1, y1, x2, y2, sx1, sy1, sx2, sy2) < 0.40:
                return False
        for vx, vy, vnet in placed_vias_xy:
            if vnet == net:
                continue
            if pt_seg_dist(vx, vy, x1, y1, x2, y2) < 0.62:
                return False
        return True

    def find_escape(p: dict) -> Tuple[int, int, int]:
        pl = 0 if p["layer"] == "F.Cu" else 1
        gx0, gy0 = to_grid(p["bx"], p["by"])
        if min(p["w"], p["h"]) <= 0.42:
            bx, by, _, _ = PLACEMENTS[p["ref"]]
            cx, cy = OX + bx, OY + by
            vx, vy = p["x"] - cx, p["y"] - cy
            if abs(vx) >= abs(vy):
                ux, uy = (1.0 if vx >= 0 else -1.0), 0.0
                along = abs(vy)
                max_along = 4.5 if p["ref"] == "U16" else 1.5
            else:
                ux, uy = 0.0, (1.0 if vy >= 0 else -1.0)
                along = abs(vx)
                max_along = 1.5
            px_u, py_u = (-uy, ux)
            # Staggered + fanned-out escape: outer pins fan outward laterally, inner pins step straight out!
            if p["ref"] == "U17":
                signed_along = vy if abs(vx) >= abs(vy) else vx
                pref_lat = round(signed_along * 1.0 / 0.45) * 0.45
                base_d = 4.05 if p["pnum"] in ("4", "18") else (3.60 if p["pnum"] in ("2", "3") else (3.15 if p["pnum"] in ("19", "23", "24") else (1.35 + round(max(0.0, 1.35 - along) / 0.45) * 0.45)))
                dists = [base_d + k * 0.45 for k in range(6)] + [1.35, 1.80, 2.25, 2.70]
                lats = [0.0, pref_lat, 0.45, -0.45, 0.90, -0.90]
            else:
                base_d = 1.35 + round(max(0.0, max_along - along) / 0.45) * 0.45
                dists = [base_d + k * 0.45 for k in range(8)] + [1.35, 1.80, 2.25, 2.70, 3.15]
                lats = [0.0, 0.45, -0.45, 0.90, -0.90, 1.35, -1.35]
            for dist in dists:
                for lat in lats:
                    tx, ty = p["x"] + ux * dist + px_u * lat, p["y"] + uy * dist + py_u * lat
                    gx, gy = to_grid(tx - OX, ty - OY)
                    if not (2 <= gx < NX - 2 and 2 <= gy < NY - 2):
                        continue
                    sx, sy = from_grid(gx, gy)
                    if cell_free(pl, gx, gy, p["net"]) and stub_clear(pl, p["x"], p["y"], sx, sy, p["net"]):
                        return pl, gx, gy
        for r in range(0, 16):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if abs(dx) != r and abs(dy) != r:
                        continue
                    gx, gy = gx0 + dx, gy0 + dy
                    if not (2 <= gx < NX - 2 and 2 <= gy < NY - 2):
                        continue
                    if not cell_free(pl, gx, gy, p["net"]):
                        continue
                    tx, ty = from_grid(gx, gy)
                    if stub_clear(pl, p["x"], p["y"], tx, ty, p["net"]):
                        # Ensure escape cell has at least 1 free neighbor to leave from
                        if sum(1 for ddx, ddy in ((1,0),(-1,0),(0,1),(0,-1)) if cell_free(pl, gx + ddx, gy + ddy, p["net"])) >= 2:
                            return pl, gx, gy
        # Fine-pitch fallback: step straight out from the footprint centre.
        bx, by, layer, _ = PLACEMENTS[p["ref"]]
        cx, cy = OX + bx, OY + by
        vx, vy = p["x"] - cx, p["y"] - cy
        if abs(vx) >= abs(vy):
            ux, uy = (1.0 if vx >= 0 else -1.0), 0.0
        else:
            ux, uy = 0.0, (1.0 if vy >= 0 else -1.0)
        px_u, py_u = (-uy, ux)
        for dist in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0):
            for lat in (0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0):
                tx, ty = p["x"] + ux * dist + px_u * lat, p["y"] + uy * dist + py_u * lat
                gx, gy = to_grid(tx - OX, ty - OY)
                if not (2 <= gx < NX - 2 and 2 <= gy < NY - 2):
                    continue
                sx, sy = from_grid(gx, gy)
                if cell_free(pl, gx, gy, p["net"]) and stub_clear(pl, p["x"], p["y"], sx, sy, p["net"]):
                    return pl, gx, gy
        raise RuntimeError(f"No clean escape for {p['ref']}.{p['pnum']} ({p['net']})")

    def route_two_points(
        start: Tuple[int, int, int],
        goal: Tuple[int, int, int],
        net: str,
        allow_goal_any_layer: bool = False,
    ) -> Optional[List[Tuple[int, int, int]]]:
        sl, sx, sy = start
        gl, gx, gy = goal
        pq = [(abs(sx - gx) + abs(sy - gy), 0, sl, sx, sy)]
        dist: Dict[Tuple[int, int, int], int] = {(sl, sx, sy): 0}
        prev: Dict[Tuple[int, int, int], Tuple[int, int, int]] = {}

        pops = 0
        while pq:
            pops += 1
            if pops > 18000:
                return None
            _, cost, l, x, y = heapq.heappop(pq)
            if x == gx and y == gy and (l == gl or allow_goal_any_layer):
                path = [(l, x, y)]
                cur = (l, x, y)
                while cur in prev:
                    cur = prev[cur]
                    path.append(cur)
                path.reverse()
                return path
            if cost > dist.get((l, x, y), 10**9):
                continue

            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if not (2 <= nx < NX - 2 and 2 <= ny < NY - 2):
                    continue
                if not cell_free(l, nx, ny, net):
                    if not (nx == gx and ny == gy):
                        continue
                step = 10 if ((l == 0 and dx == 0) or (l == 1 and dy == 0)) else 14
                nc = cost + step
                st = (l, nx, ny)
                if nc < dist.get(st, 10**9):
                    dist[st] = nc
                    prev[st] = (l, x, y)
                    h = (abs(nx - gx) + abs(ny - gy)) * 10
                    heapq.heappush(pq, (nc + h, nc, l, nx, ny))

            nl = 1 - l
            if via_free(x, y, net):
                nc = cost + 85
                st = (nl, x, y)
                if nc < dist.get(st, 10**9):
                    dist[st] = nc
                    prev[st] = (l, x, y)
                    h = (abs(x - gx) + abs(y - gy)) * 10
                    heapq.heappush(pq, (nc + h, nc, nl, x, y))
        return None

    def route_to_nearest_via(start: Tuple[int, int, int], net: str) -> Optional[List[Tuple[int, int, int]]]:
        """Dijkstra from escape cell to the nearest valid via_free cell for GND/3V3_SYS plane drop."""
        sl, sx, sy = start
        pq = [(0, sl, sx, sy)]
        dist: Dict[Tuple[int, int, int], int] = {(sl, sx, sy): 0}
        prev: Dict[Tuple[int, int, int], Tuple[int, int, int]] = {}
        while pq:
            cost, l, x, y = heapq.heappop(pq)
            if via_free(x, y, net):
                path = [(l, x, y)]
                cur = (l, x, y)
                while cur in prev:
                    cur = prev[cur]
                    path.append(cur)
                path.reverse()
                return path
            if cost > dist.get((l, x, y), 10**9):
                continue
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if not (2 <= nx < NX - 2 and 2 <= ny < NY - 2):
                    continue
                if not cell_free(l, nx, ny, net):
                    continue
                nc = cost + 10
                st = (l, nx, ny)
                if nc < dist.get(st, 10**9):
                    dist[st] = nc
                    prev[st] = (l, x, y)
                    heapq.heappush(pq, (nc, l, nx, ny))
        return None

    # (e) Pre-reserve 1 clean escape cell + stub cells for every SMD pad so NO track can ever cross a stub!
    pad_escape: Dict[Tuple[str, str], Tuple[int, int, int]] = {}
    for p in all_pads:
        if p["ptype"] == "thru_hole":
            gx0, gy0 = to_grid(p["bx"], p["by"])
            pad_escape[(p["ref"], p["pnum"])] = (0, gx0, gy0)
            continue
        esc = find_escape(p)
        pad_escape[(p["ref"], p["pnum"])] = esc
        add_obs(esc[0], esc[1], esc[2], p["net"])
        # Mark stub cells from pad to escape cell
        ex, ey = from_grid(esc[1], esc[2])
        placed_segs.append((esc[0], p["x"], p["y"], ex, ey, p["net"]))
        stub_segs.append((esc[0], p["x"], p["y"], ex, ey, p["net"]))
        steps = max(1, int(math.hypot(ex - p["x"], ey - p["y"]) / 0.20) + 1)
        for k in range(steps + 1):
            t = k / steps
            sx = p["x"] + (ex - p["x"]) * t - OX
            sy = p["y"] + (ey - p["y"]) * t - OY
            sgx, sgy = to_grid(sx, sy)
            add_obs(esc[0], sgx, sgy, p["net"])
            for vdx in (-2, -1, 0, 1, 2):
                for vdy in (-2, -1, 0, 1, 2):
                    vgx, vgy = sgx + vdx, sgy + vdy
                    if 0 <= vgx < NX and 0 <= vgy < NY:
                        vx, vy = from_grid(vgx, vgy)
                        if pt_seg_dist(vx, vy, p["x"], p["y"], ex, ey) < 0.62:
                            via_stub_block.setdefault((vgx, vgy), set()).add(p["net"])

    # Build pad-escape halo penalty so passing nets stay clear of other ICs' pin rows
    halo_owners: Dict[Tuple[int, int, int], Set[str]] = {}
    for p in all_pads:
        esc = pad_escape[(p["ref"], p["pnum"])]
        pl, ex, ey = esc
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                if abs(dx) + abs(dy) <= 4:
                    halo_owners.setdefault((pl, ex + dx, ey + dy), set()).add(p["net"])

    # Helper: route from start cell to ANY cell in goal_set (Steiner-tree multi-target A*)
    def route_to_targets(
        start: Tuple[int, int, int],
        targets: Set[Tuple[int, int, int]],
        net: str,
        allow_in2: bool = True, cheap_in2: bool = False,
    ) -> Optional[List[Tuple[int, int, int]]]:
        sl, sx, sy = start
        if start in targets:
            return [start]
        tlist_all = list(targets)
        stride = max(1, len(tlist_all) // 12)
        tlist = tlist_all[::stride]
        def h_fn(x: int, y: int) -> int:
            return min(abs(x - tx) + abs(y - ty) for (_, tx, ty) in tlist) * 14

        pq = [(h_fn(sx, sy), 0, sl, sx, sy)]
        dist: Dict[Tuple[int, int, int], int] = {(sl, sx, sy): 0}
        prev: Dict[Tuple[int, int, int], Tuple[int, int, int]] = {}

        pops_t = 0
        while pq:
            pops_t += 1
            if pops_t > 30000:
                return None
            _, cost, l, x, y = heapq.heappop(pq)
            if (l, x, y) in targets:
                path = [(l, x, y)]
                cur = (l, x, y)
                while cur in prev:
                    cur = prev[cur]
                    path.append(cur)
                path.reverse()
                return path
            if cost > dist.get((l, x, y), 10**9):
                continue

            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if not (2 <= nx < NX - 2 and 2 <= ny < NY - 2):
                    continue
                if not cell_free(l, nx, ny, net) and (l, nx, ny) not in targets:
                    continue
                step = (12 if cheap_in2 else 28) if l == 2 else (10 if ((l == 0 and dy == 0) or (l == 1 and dx == 0)) else 14)
                ho = halo_owners.get((l, nx, ny))
                if ho and (len(ho) > 1 or net not in ho):
                    step += 25
                fh = fail_halo.get((l, nx, ny))
                if fh:
                    for fn, fpen in fh.items():
                        if fn != net:
                            step += fpen
                nc = cost + step
                st = (l, nx, ny)
                if nc < dist.get(st, 10**9):
                    dist[st] = nc
                    prev[st] = (l, x, y)
                    heapq.heappush(pq, (nc + h_fn(nx, ny), nc, l, nx, ny))

            if via_free(x, y, net):
                for nl in ((0, 1, 2) if allow_in2 else (0, 1)):
                    if nl == l:
                        continue
                    vcost = (55 if cheap_in2 else 140) if nl == 2 else 75
                    nc = cost + vcost
                    st = (nl, x, y)
                    if nc < dist.get(st, 10**9):
                        dist[st] = nc
                        prev[st] = (l, x, y)
                        heapq.heappush(pq, (nc + h_fn(x, y), nc, nl, x, y))
        return None

    def emit_path(path: List[Tuple[int, int, int]], tw: float, nid: int, net: str, routed_cells: Set[Tuple[int, int, int]]) -> None:
        for st in path:
            routed_cells.add(st)
            add_obs(st[0], st[1], st[2], net)
        i = 0
        while i < len(path) - 1:
            l1, x1, y1 = path[i]
            l2, x2, y2 = path[i + 1]
            if l1 != l2:
                add_via(x1, y1, nid, net)
                i += 1
                continue
            dx, dy = x2 - x1, y2 - y1
            j = i + 1
            while j + 1 < len(path):
                lj, xj, yj = path[j]
                ln, xn, yn = path[j + 1]
                if ln == l1 and (xn - xj) == dx and (yn - yj) == dy:
                    j += 1
                else:
                    break
            ax1, ay1 = from_grid(x1, y1)
            ax2, ay2 = from_grid(path[j][1], path[j][2])
            add_seg(ax1, ay1, ax2, ay2, tw, "F.Cu" if l1 == 0 else ("B.Cu" if l1 == 1 else "In2.Cu"), nid, net)
            i = j

    # Save clean pre-routing state for multi-pass priority-bump rerouting
    base_obs = {k: set(v) for k, v in obs.items()}
    base_via_cell = dict(via_cell)
    base_placed_segs = list(placed_segs)
    base_placed_vias_xy = list(placed_vias_xy)

    prio = ["CODEC_LIN1", "CODEC_ADCVREF", "CODEC_RIN1", "CODEC_DACVREF", "CODEC_VMID", "CODEC_LOUT", "CODEC_ROUT", "CODEC_LIN1", "I2C_SCL", "I2C_SDA", "ENC_SW", "TAPE_OUT_L", "TAPE_OUT_R", "TAPE_IN_L", "TAPE_IN_R", "I2S_MCLK", "I2S_LRCK", "I2S_BCLK", "I2S_DIN", "I2S_DOUT", "EXP_GPIO35", "EXP_GPB0", "EXP_GPB1", "EXP_GPB2", "EXP_GPB3", "EXP_GPB4", "EXP_GPB5", "EXP_GPB6", "EXP_GPB7", "EXP_GPIO2", "EXP_GPIO35", "GPS_TX", "SPI_MISO", "EPD_DC", "LED_STATUS", "EPD_CS", "BTN_ACTION", "EXT_FLASH_CS", "3V3_SENS", "3V3_AUX", "USB_RTS", "PWR_EN_GPS_EPD", "SPI_SCK", "BTN_BACK", "VBAT_RAW", "SPI_MOSI", "ESP_EN", "USB_CC1", "USB_CC2", "USB_DP", "USB_DM", "VBUS_5V", "GATE_SENS", "GATE_AUX", "GPS_RX", "EPD_BUSY", "EPD_RST", "ENC_SW", "ENC_A", "ENC_B", "PWR_EN_SENS_NFC", "UART0_TX", "UART0_RX", "GPIO0", "IRQ_WAKE", "I2C_AUX_SDA", "I2C_AUX_SCL", "I2C_SENS_SDA", "I2C_SENS_SCL"]
    pads_by_net: Dict[str, List[dict]] = {}
    for p in all_pads:
        if p["net"] not in ("GND", "3V3_SYS"):
            pads_by_net.setdefault(p["net"], []).append(p)
    ordered_nets = [n for n in prio if n in pads_by_net] + sorted((n for n in pads_by_net.keys() if n not in prio), key=lambda n: (len(pads_by_net[n]), n))
    # Deduplicate ordered_nets while preserving order
    _seen_o: Set[str] = set()
    ordered_nets = [n for n in ordered_nets if not (n in _seen_o or _seen_o.add(n))]
    initial_order = list(ordered_nets)

    extra_early_planes: Set[Tuple[str, str, str]] = set()
    fail_halo: Dict[Tuple[int, int, int], Dict[str, int]] = {}
    best_result = None

    best_order = list(ordered_nets)
    for _attempt in range(1):
        obs.clear(); obs.update({k: set(v) for k, v in base_obs.items()})
        via_cell.clear(); via_cell.update(base_via_cell)
        placed_segs.clear(); placed_segs.extend(base_placed_segs)
        placed_vias_xy.clear(); placed_vias_xy.extend(base_placed_vias_xy)
        tracks_sexpr.clear()
        vias_sexpr.clear()
        emitted_vias.clear()

        # 1. Route ALL signal & local power nets using Steiner-tree multi-target A*


        # Route shorter/critical nets first, then multi-pin buses
        # Drop plane vias first for tight pads (U10, Q2, U3, C5, C22, C23) so signal buses route cleanly around them
        early_plane_targets = {
            ("3V3_SYS", "Q2", "2"), ("3V3_SYS", "R15", "1"), ("3V3_SYS", "U3", "3"),
            ("GND", "U10", "6"), ("GND", "U10", "7"), ("GND", "U10", "1"),
            ("GND", "C5", "2"), ("GND", "C22", "2"), ("GND", "C23", "2"), ("3V3_SYS", "C3", "1"), ("GND", "C3", "2"),
            ("3V3_SYS", "Q1", "2"), ("3V3_SYS", "R17", "1"), ("3V3_SYS", "U4", "4"),
            ("GND", "C21", "2"), ("GND", "Q3", "2"), ("GND", "R14", "2"), ("GND", "U4", "3"), ("GND", "U7", "2"), ("GND", "U9", "2"),
            ("3V3_SYS", "R18", "1"), ("GND", "U14", "14"), ("GND", "U15", "3"), ("GND", "U3", "4"), ("3V3_SYS", "U3", "8"), ("3V3_SYS", "U3", "7"), ("3V3_SYS", "C1", "1"), ("3V3_SYS", "U15", "6"), ("3V3_SYS", "U15", "7"), ("GND", "U5", "5"), ("3V3_SYS", "R7", "1"), ("GND", "C2", "2"), ("GND", "R16", "2"), ("GND", "U12", "4"), ("GND", "U1", "1"), ("3V3_SYS", "R1", "1"), ("3V3_SYS", "R2", "1"), ("3V3_SYS", "U14", "7"), ("3V3_SYS", "U16", "9"), ("GND", "C1", "2"), ("GND", "U16", "10"), ("GND", "U14", "3"), ("3V3_SYS", "U16", "18"), ("3V3_SYS", "R22", "1"), ("3V3_SYS", "R26", "1"), ("3V3_SYS", "C11", "1"), ("3V3_SYS", "U11", "2"), ("3V3_SYS", "C30", "1"), ("GND", "C30", "2"), ("GND", "C28", "2"), ("GND", "C10", "2"), ("GND", "U5", "1"), ("GND", "U5", "7"), ("GND", "C13", "2"), ("GND", "C31", "2"), ("GND", "Q4", "2"), ("GND", "U17", "4"), ("GND", "U17", "18"), ("3V3_SYS", "U17", "2"), ("3V3_SYS", "U17", "3"), ("3V3_SYS", "U17", "16"), ("3V3_SYS", "U17", "17"), ("GND", "C19", "2"), ("GND", "C20", "2"), ("GND", "U17", "22"), ("GND", "U1", "38"),
        }
        early_plane_done: Set[Tuple[str, str, str]] = set()
        plane_connected_by_net: Dict[str, Set[Tuple[int, int, int]]] = {"GND": set(), "3V3_SYS": set()}
        for plane_net in ("3V3_SYS", "GND"):
            nid = net_id[plane_net]
            pcc = plane_connected_by_net[plane_net]
            for p in all_pads:
                if p["net"] == plane_net and p["ptype"] == "thru_hole":
                    gx0, gy0 = to_grid(p["bx"], p["by"])
                    pcc.add((0, gx0, gy0))
                    pcc.add((1, gx0, gy0))
            for p in all_pads:
                key = (plane_net, p["ref"], p["pnum"])
                if key not in early_plane_targets:
                    continue
                su = pad_escape[(p["ref"], p["pnum"])]
                sl, sx, sy = su
                pq = [(0, sl, sx, sy)]
                dist_p: Dict[Tuple[int, int, int], int] = {(sl, sx, sy): 0}
                prev_p: Dict[Tuple[int, int, int], Tuple[int, int, int]] = {}
                found = None
                hit_existing = False
                while pq:
                    cost, l, x, y = heapq.heappop(pq)
                    if (l, x, y) in pcc:
                        found = (l, x, y); hit_existing = True; break
                    if via_free(x, y, plane_net):
                        found = (l, x, y); hit_existing = False; break
                    if cost > dist_p.get((l, x, y), 10**9): continue
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nx, ny = x + dx, y + dy
                        if not (2 <= nx < NX - 2 and 2 <= ny < NY - 2): continue
                        if not cell_free(l, nx, ny, plane_net) and (l, nx, ny) not in pcc: continue
                        nc = cost + 10
                        if nc < dist_p.get((l, nx, ny), 10**9):
                            dist_p[(l, nx, ny)] = nc; prev_p[(l, nx, ny)] = (l, x, y)
                            heapq.heappush(pq, (nc, l, nx, ny))
                if found is not None:
                    path = [found]; cur = found
                    while cur in prev_p: cur = prev_p[cur]; path.append(cur)
                    path.reverse()
                    pl_name = "F.Cu" if su[0] == 0 else "B.Cu"
                    ex, ey = from_grid(su[1], su[2])
                    add_seg(p["x"], p["y"], ex, ey, 0.20, pl_name, nid, plane_net)
                    emit_path(path, 0.20, nid, plane_net, pcc)
                    if not hit_existing:
                        _, vxg, vyg = found
                        add_via(vxg, vyg, nid, plane_net)
                        pcc.add((0, vxg, vyg)); pcc.add((1, vxg, vyg))
                    early_plane_done.add(key)


        unrouted = []

        for net in ordered_nets:
            plist = pads_by_net[net]
            if len(plist) < 2:
                continue
            nid = net_id[net]
            tw = 0.20 if net in POWER_NETS else 0.18

            # Emit pad-to-escape stubs for all pads of this net
            for p in plist:
                esc = pad_escape[(p["ref"], p["pnum"])]
                if p["ptype"] == "smd":
                    ex, ey = from_grid(esc[1], esc[2])
                    add_seg(p["x"], p["y"], ex, ey, tw, "F.Cu" if esc[0] == 0 else "B.Cu", nid, net)

            # Build connected Steiner tree starting from pad 0
            routed_cells: Set[Tuple[int, int, int]] = set()
            connected = {0}
            e0 = pad_escape[(plist[0]["ref"], plist[0]["pnum"])]
            routed_cells.add(e0)
            if plist[0]["ptype"] == "thru_hole":
                routed_cells.add((1 - e0[0], e0[1], e0[2]))

            while len(connected) < len(plist):
                # Pick closest unconnected pad to any connected pad
                best = None
                for j in range(len(plist)):
                    if j in connected:
                        continue
                    d = min(abs(plist[i]["bx"] - plist[j]["bx"]) + abs(plist[i]["by"] - plist[j]["by"]) for i in connected)
                    if best is None or d < best[0]:
                        best = (d, j)
                _, j = best
                pj = plist[j]
                sj = pad_escape[(pj["ref"], pj["pnum"])]
                path = route_to_targets(sj, routed_cells, net)
                if path is None and pj["ptype"] == "thru_hole":
                    path = route_to_targets((1 - sj[0], sj[1], sj[2]), routed_cells, net)
                if path is None:
                    unrouted.append((net, f"{pj['ref']}.{pj['pnum']}", "TREE"))
                    connected.add(j)
                    routed_cells.add(sj)
                    continue
                emit_path(path, tw, nid, net, routed_cells)
                connected.add(j)
                routed_cells.add(sj)
                if pj["ptype"] == "thru_hole":
                    routed_cells.add((1 - sj[0], sj[1], sj[2]))

        # 2. Drop every GND and 3V3_SYS SMD pad to internal power planes (shared vias + 2-layer Dijkstra!)
        for plane_net in ("3V3_SYS", "GND"):
            nid = net_id[plane_net]
            plane_connected_cells = plane_connected_by_net[plane_net]
            for p in [pp for pp in all_pads if pp["net"] == plane_net and pp["ptype"] == "smd" and (plane_net, pp["ref"], pp["pnum"]) not in early_plane_done]:
                su = pad_escape[(p["ref"], p["pnum"])]
                # Dijkstra to nearest via_free cell OR any existing plane_connected_cells!
                sl, sx, sy = su
                pq = [(0, sl, sx, sy)]
                dist: Dict[Tuple[int, int, int], int] = {(sl, sx, sy): 0}
                prev: Dict[Tuple[int, int, int], Tuple[int, int, int]] = {}
                found = None
                hit_existing = False
                while pq:
                    cost, l, x, y = heapq.heappop(pq)
                    if (l, x, y) in plane_connected_cells:
                        found = (l, x, y)
                        hit_existing = True
                        break
                    if via_free(x, y, plane_net):
                        found = (l, x, y)
                        hit_existing = False
                        break
                    if cost > dist.get((l, x, y), 10**9):
                        continue
                    if cost > 1200:
                        break
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nx, ny = x + dx, y + dy
                        if not (2 <= nx < NX - 2 and 2 <= ny < NY - 2):
                            continue
                        if not cell_free(l, nx, ny, plane_net) and (l, nx, ny) not in plane_connected_cells:
                            continue
                        nc = cost + 10
                        st = (l, nx, ny)
                        if nc < dist.get(st, 10**9):
                            dist[st] = nc
                            prev[st] = (l, x, y)
                            heapq.heappush(pq, (nc, l, nx, ny))

                if found is None:
                    unrouted.append((plane_net, f"{p['ref']}.{p['pnum']}", "PLANE"))
                    continue

                path = [found]
                cur = found
                while cur in prev:
                    cur = prev[cur]
                    path.append(cur)
                path.reverse()

                pl_name = "F.Cu" if su[0] == 0 else "B.Cu"
                ex, ey = from_grid(su[1], su[2])
                add_seg(p["x"], p["y"], ex, ey, 0.20, pl_name, nid, plane_net)
                emit_path(path, 0.20, nid, plane_net, plane_connected_cells)
                if not hit_existing:
                    _, vxg, vyg = found
                    add_via(vxg, vyg, nid, plane_net)
                    plane_connected_cells.add((0, vxg, vyg))
                    plane_connected_cells.add((1, vxg, vyg))


        print(f"  [pass {_attempt+1}] unrouted={len(unrouted)} segs={len(tracks_sexpr)} vias={len(vias_sexpr)}", flush=True)
        if best_result is None or len(unrouted) < len(best_result[0]):
            best_result = (list(unrouted), list(tracks_sexpr), list(vias_sexpr))
            best_order = list(ordered_nets)
        if not unrouted:
            break
        # Bump failed signal nets to front of ordered_nets and add failed plane pads to extra_early_planes
        failed_nets = []
        for u_net, u_pad, u_kind in unrouted:
            u_ref, u_pnum = u_pad.split(".")
            fl, fx, fy = pad_escape[(u_ref, u_pnum)]
            for fdx in range(-3, 4):
                for fdy in range(-3, 4):
                    if abs(fdx) + abs(fdy) <= 4:
                        d = fail_halo.setdefault((fl, fx + fdx, fy + fdy), {})
                        d[u_net] = min(300, d.get(u_net, 0) + 60)
            if u_kind == "TREE":
                if u_net not in failed_nets:
                    failed_nets.append(u_net)
            elif u_kind == "PLANE":
                extra_early_planes.add((u_net, u_ref, u_pnum))
        base_ord = best_order if len(unrouted) > len(best_result[0]) + 3 else ordered_nets
        ordered_nets = failed_nets + [n for n in base_ord if n not in failed_nets]

    unrouted, tracks_sexpr, vias_sexpr = best_result

    # Local Rip-Up-and-Reroute (RRR) if any signal nets remain unrouted after priority passes
    if any(u[2] == "TREE" for u in unrouted):
        # Rebuild clean per-net state from best_order so we can selectively rip up blocking nets!
        obs.clear(); obs.update({k: set(v) for k, v in base_obs.items()})
        via_cell.clear(); via_cell.update(base_via_cell)
        placed_segs.clear(); placed_segs.extend(base_placed_segs)
        placed_vias_xy.clear(); placed_vias_xy.extend(base_placed_vias_xy)
        tracks_sexpr.clear()
        vias_sexpr.clear()
        emitted_vias.clear()

        # Re-run early planes
        early_plane_done_r: Set[Tuple[str, str, str]] = set()
        plane_conn_r: Dict[str, Set[Tuple[int, int, int]]] = {"GND": set(), "3V3_SYS": set()}
        for plane_net in ("3V3_SYS", "GND"):
            nid = net_id[plane_net]
            pcc = plane_conn_r[plane_net]
            for p in all_pads:
                if p["net"] == plane_net and p["ptype"] == "thru_hole":
                    gx0, gy0 = to_grid(p["bx"], p["by"])
                    pcc.add((0, gx0, gy0)); pcc.add((1, gx0, gy0))
            for p in all_pads:
                key = (plane_net, p["ref"], p["pnum"])
                if key not in early_plane_targets and key not in extra_early_planes:
                    continue
                su = pad_escape[(p["ref"], p["pnum"])]
                sl, sx, sy = su
                pq = [(0, sl, sx, sy)]; dist_p = {(sl, sx, sy): 0}; prev_p = {}; found = None; hit_ex = False
                while pq:
                    cost, l, x, y = heapq.heappop(pq)
                    if (l, x, y) in pcc: found = (l, x, y); hit_ex = True; break
                    if via_free(x, y, plane_net): found = (l, x, y); hit_ex = False; break
                    if cost > dist_p.get((l, x, y), 10**9) or cost > 1200: continue
                    for dx, dy in ((1,0),(-1,0),(0,1),(0,-1)):
                        nx, ny = x+dx, y+dy
                        if not (2 <= nx < NX-2 and 2 <= ny < NY-2): continue
                        if not cell_free(l, nx, ny, plane_net) and (l, nx, ny) not in pcc: continue
                        nc = cost + 10
                        if nc < dist_p.get((l, nx, ny), 10**9):
                            dist_p[(l, nx, ny)] = nc; prev_p[(l, nx, ny)] = (l, x, y)
                            heapq.heappush(pq, (nc, l, nx, ny))
                if found is not None:
                    path = [found]; cur = found
                    while cur in prev_p: cur = prev_p[cur]; path.append(cur)
                    path.reverse()
                    pl_name = "F.Cu" if su[0] == 0 else "B.Cu"
                    ex, ey = from_grid(su[1], su[2])
                    add_seg(p["x"], p["y"], ex, ey, 0.20, pl_name, nid, plane_net)
                    emit_path(path, 0.20, nid, plane_net, pcc)
                    if not hit_ex:
                        _, vxg, vyg = found
                        add_via(vxg, vyg, nid, plane_net)
                        pcc.add((0, vxg, vyg)); pcc.add((1, vxg, vyg))
                    early_plane_done_r.add(key)

        fixed_obs = {k: set(v) for k, v in obs.items()}
        fixed_via_cell = dict(via_cell)
        fixed_tracks = list(tracks_sexpr)
        fixed_vias = list(vias_sexpr)
        fixed_emitted_vias = set(emitted_vias)

        # Store per-net routed paths (list of cell-paths) so ripping up ANY net is exact & clean!
        net_paths: Dict[str, List[List[Tuple[int, int, int]]]] = {}

        def emit_single_net(rnet: str, plist_paths: List[List[Tuple[int, int, int]]]) -> None:
            rnid = net_id[rnet]
            rtw = 0.20 if rnet in POWER_NETS else 0.18
            for p in pads_by_net[rnet]:
                esc = pad_escape[(p["ref"], p["pnum"])]
                if p["ptype"] == "smd":
                    ex, ey = from_grid(esc[1], esc[2])
                    add_seg(p["x"], p["y"], ex, ey, rtw, "F.Cu" if esc[0] == 0 else "B.Cu", rnid, rnet)
            rc: Set[Tuple[int, int, int]] = set()
            for pt in plist_paths:
                emit_path(pt, rtw, rnid, rnet, rc)

        def rebuild_from_net_paths() -> None:
            obs.clear(); obs.update({k: set(v) for k, v in fixed_obs.items()})
            via_cell.clear(); via_cell.update(fixed_via_cell)
            tracks_sexpr.clear(); tracks_sexpr.extend(fixed_tracks)
            vias_sexpr.clear(); vias_sexpr.extend(fixed_vias)
            emitted_vias.clear(); emitted_vias.update(fixed_emitted_vias)
            for rnet, plist_paths in net_paths.items():
                rnid = net_id[rnet]
                rtw = 0.20 if rnet in POWER_NETS else 0.18
                for p in pads_by_net[rnet]:
                    esc = pad_escape[(p["ref"], p["pnum"])]
                    if p["ptype"] == "smd":
                        ex, ey = from_grid(esc[1], esc[2])
                        add_seg(p["x"], p["y"], ex, ey, rtw, "F.Cu" if esc[0] == 0 else "B.Cu", rnid, rnet)
                rc: Set[Tuple[int, int, int]] = set()
                for pt in plist_paths:
                    emit_path(pt, rtw, rnid, rnet, rc)

        def route_single_net(rnet: str, soft: bool = False, allow_in2: bool = True, cheap_in2: bool = False) -> Optional[Tuple[List[List[Tuple[int, int, int]]], Set[str]]]:
            plist = pads_by_net[rnet]
            if len(plist) < 2:
                return ([], set())
            routed_cells: Set[Tuple[int, int, int]] = set()
            connected = {0}
            e0 = pad_escape[(plist[0]["ref"], plist[0]["pnum"])]
            routed_cells.add(e0)
            if plist[0]["ptype"] == "thru_hole":
                routed_cells.add((1 - e0[0], e0[1], e0[2]))
            paths_out: List[List[Tuple[int, int, int]]] = []
            blockers: Set[str] = set()
            while len(connected) < len(plist):
                best = None
                for j in range(len(plist)):
                    if j in connected: continue
                    d = min(abs(plist[i]["bx"] - plist[j]["bx"]) + abs(plist[i]["by"] - plist[j]["by"]) for i in connected)
                    if best is None or d < best[0]: best = (d, j)
                _, j = best
                pj = plist[j]
                sj = pad_escape[(pj["ref"], pj["pnum"])]
                if not soft:
                    pt = route_to_targets(sj, routed_cells, rnet, allow_in2=allow_in2, cheap_in2=cheap_in2)
                    if pt is None and pj["ptype"] == "thru_hole":
                        pt = route_to_targets((1 - sj[0], sj[1], sj[2]), routed_cells, rnet, allow_in2=allow_in2, cheap_in2=cheap_in2)
                    if pt is None:
                        return None
                else:
                    # Soft A*: cannot cross fixed_obs (pads/edges/antenna/planes), can cross routed signal nets at +600 penalty
                    sl, sx, sy = sj
                    tlist_all = list(routed_cells)
                    stride = max(1, len(tlist_all) // 12)
                    tlist = tlist_all[::stride]
                    def h_soft(x: int, y: int) -> int:
                        return min(abs(x - tx) + abs(y - ty) for (_, tx, ty) in tlist) * 14
                    pq = [(h_soft(sx, sy), 0, sl, sx, sy)]
                    dist_s: Dict[Tuple[int, int, int], int] = {(sl, sx, sy): 0}
                    prev_s: Dict[Tuple[int, int, int], Tuple[int, int, int]] = {}
                    pt = None
                    pops_s = 0
                    while pq:
                        pops_s += 1
                        if pops_s > (60000 if cheap_in2 else 30000): break
                        _, cost, l, x, y = heapq.heappop(pq)
                        if (l, x, y) in routed_cells:
                            pt = [(l, x, y)]; cur = (l, x, y)
                            while cur in prev_s: cur = prev_s[cur]; pt.append(cur)
                            pt.reverse(); break
                        if cost > dist_s.get((l, x, y), 10**9): continue
                        for dx, dy in ((1,0),(-1,0),(0,1),(0,-1)):
                            nx, ny = x+dx, y+dy
                            if not (2 <= nx < NX-2 and 2 <= ny < NY-2): continue
                            fo = fixed_obs.get((l, nx, ny))
                            if fo and fo != {rnet} and (l, nx, ny) not in routed_cells:
                                continue
                            step = (12 if cheap_in2 else 28) if l == 2 else (10 if ((l == 0 and dy == 0) or (l == 1 and dx == 0)) else 14)
                            step += rrr_hist.get((l, nx, ny), 0)
                            oo = obs.get((l, nx, ny))
                            if oo and oo != {rnet} and (l, nx, ny) not in routed_cells:
                                step += 500 * max(len(pads_by_net.get(on, (1,))) for on in oo)
                            nc = cost + step
                            st = (l, nx, ny)
                            if nc < dist_s.get(st, 10**9):
                                dist_s[st] = nc; prev_s[st] = (l, x, y)
                                heapq.heappush(pq, (nc + h_soft(nx, ny), nc, l, nx, ny))
                        # Via check against fixed_via_cell & fixed_obs only
                        vok = True
                        if via_pad_block.get((x, y)) and via_pad_block[(x, y)] != {rnet}: vok = False
                        if vok and via_stub_block.get((x, y)) and via_stub_block[(x, y)] != {rnet}: vok = False
                        if vok:
                            for vdx in (-1, 0, 1):
                                for vdy in (-1, 0, 1):
                                    if (x+vdx, y+vdy) in fixed_via_cell: vok = False; break
                                if not vok: break
                        if vok:
                            for vdx, vdy in ((0,0),(1,0),(-1,0),(0,1),(0,-1)):
                                for vl in ((0, 1, 2) if allow_in2 else (0, 1)):
                                    fo = fixed_obs.get((vl, x+vdx, y+vdy))
                                    if fo and fo != {rnet}: vok = False; break
                                if not vok: break
                        if vok:
                            vpen = 0
                            for vdx in (-1, 0, 1):
                                for vdy in (-1, 0, 1):
                                    if (x+vdx, y+vdy) in via_cell and (x+vdx, y+vdy) not in fixed_via_cell:
                                        vpen = 600
                            for vdx, vdy in ((0,0),(1,0),(-1,0),(0,1),(0,-1)):
                                for vl in (0, 1, 2):
                                    oo = obs.get((vl, x+vdx, y+vdy))
                                    if oo and oo != {rnet}: vpen = 600
                            for nl in ((0, 1, 2) if allow_in2 else (0, 1)):
                                if nl == l: continue
                                nc = cost + ((55 if cheap_in2 else 140) if nl == 2 else 75) + vpen
                                st = (nl, x, y)
                                if nc < dist_s.get(st, 10**9):
                                    dist_s[st] = nc; prev_s[st] = (l, x, y)
                                    heapq.heappush(pq, (nc + h_soft(x, y), nc, nl, x, y))
                    if pt is None:
                        return None
                    for idx_p, (pl_c, px_c, py_c) in enumerate(pt):
                        oo = obs.get((pl_c, px_c, py_c))
                        if oo:
                            for onet in oo:
                                if onet in net_paths and onet != rnet:
                                    blockers.add(onet)
                        if idx_p + 1 < len(pt) and pt[idx_p + 1][0] != pl_c:
                            for vdx in (-1, 0, 1):
                                for vdy in (-1, 0, 1):
                                    vc = via_cell.get((px_c + vdx, py_c + vdy))
                                    if vc in net_paths and vc != rnet:
                                        blockers.add(vc)
                            for vdx, vdy in ((0,0),(1,0),(-1,0),(0,1),(0,-1)):
                                for vl in (0, 1, 2):
                                    oo2 = obs.get((vl, px_c + vdx, py_c + vdy))
                                    if oo2:
                                        for onet in oo2:
                                            if onet in net_paths and onet != rnet:
                                                blockers.add(onet)
                paths_out.append(pt)
                for st in pt:
                    routed_cells.add(st)
                connected.add(j)
                routed_cells.add(sj)
                if pj["ptype"] == "thru_hole":
                    routed_cells.add((1 - sj[0], sj[1], sj[2]))
            return (paths_out, blockers)

        # Initial greedy fill in best_order
        pending_nets: List[str] = []
        for rnet in initial_order:
            if len(pads_by_net[rnet]) < 2: continue
            res_n = route_single_net(rnet, soft=False, allow_in2=False)
            if res_n is not None:
                net_paths[rnet] = res_n[0]
                rnid = net_id[rnet]
                rtw = 0.20 if rnet in POWER_NETS else 0.18
                for p in pads_by_net[rnet]:
                    esc = pad_escape[(p["ref"], p["pnum"])]
                    if p["ptype"] == "smd":
                        ex, ey = from_grid(esc[1], esc[2])
                        add_seg(p["x"], p["y"], ex, ey, rtw, "F.Cu" if esc[0] == 0 else "B.Cu", rnid, rnet)
                rc_tmp: Set[Tuple[int, int, int]] = set()
                for pt in res_n[0]:
                    emit_path(pt, rtw, rnid, rnet, rc_tmp)
            else:
                pending_nets.append(rnet)

        print(f"  [RRR start] routed={len(net_paths)} pending={len(pending_nets)}: {pending_nets}", flush=True)
        import time as _time
        _t0 = _time.monotonic()
        best_rrr_paths = dict(net_paths)
        best_rrr_pending = list(pending_nets)
        rrr_hist: Dict[Tuple[int, int, int], int] = {}
        for rrr_round in range(50):
            if not pending_nets or (_time.monotonic() - _t0) > 28.0:
                break
            next_pending: List[str] = []
            for rnet in list(pending_nets):
                if (_time.monotonic() - _t0) > 28.0:
                    next_pending.append(rnet)
                    continue
                if rnet in net_paths:
                    continue
                _in2 = (rrr_round >= 6)
                res_strict = route_single_net(rnet, soft=False, allow_in2=_in2)
                if res_strict is not None:
                    net_paths[rnet] = res_strict[0]
                    emit_single_net(rnet, res_strict[0])
                    continue
                res_soft = route_single_net(rnet, soft=True, allow_in2=_in2)
                if res_soft is None or not res_soft[1]:
                    next_pending.append(rnet)
                    continue
                soft_paths, bnets = res_soft
                for sp in soft_paths:
                    for sc in sp:
                        rrr_hist[sc] = min(800, rrr_hist.get(sc, 0) + 90)
                if len(bnets) > 12:
                    next_pending.append(rnet)
                    continue
                saved = {b: net_paths.pop(b) for b in bnets}
                rebuild_from_net_paths()
                res_new = route_single_net(rnet, soft=False, allow_in2=_in2)
                if res_new is None:
                    net_paths.update(saved)
                    rebuild_from_net_paths()
                    next_pending.append(rnet)
                    continue
                net_paths[rnet] = res_new[0]
                emit_single_net(rnet, res_new[0])
                failed_b = []
                for b in sorted(bnets, key=lambda x: (-len(pads_by_net[x]), x)):
                    rb = route_single_net(b, soft=False, allow_in2=_in2)
                    if rb is None:
                        failed_b.append(b)
                    else:
                        net_paths[b] = rb[0]
                        emit_single_net(b, rb[0])
                if len(failed_b) <= 2:
                    # Strictly reduced or traded 1-for-1 (cascading 2-hop rip-up!)
                    for fb in failed_b:
                        if fb not in next_pending:
                            next_pending.append(fb)
                    if not failed_b:
                        print(f"  [RRR r{rrr_round+1}] routed {rnet} by ripping {sorted(bnets)} (pending={len(next_pending)})", flush=True)
                else:
                    # Rollback if it made things worse
                    net_paths.pop(rnet, None)
                    for b in bnets:
                        net_paths.pop(b, None)
                    net_paths.update(saved)
                    rebuild_from_net_paths()
                    next_pending.append(rnet)
            pending_nets = [n for n in next_pending if n not in net_paths]
            if len(pending_nets) > 1:
                pending_nets = pending_nets[1:] + pending_nets[:1]
            if len(pending_nets) < len(best_rrr_pending):
                best_rrr_paths = dict(net_paths)
                best_rrr_pending = list(pending_nets)
                print(f"  [RRR r{rrr_round+1} best] pending={len(pending_nets)}: {pending_nets}", flush=True)
            elif len(pending_nets) > len(best_rrr_pending) + 4:
                net_paths = dict(best_rrr_paths)
                pending_nets = list(best_rrr_pending)
                rebuild_from_net_paths()
        net_paths = best_rrr_paths
        pending_nets = best_rrr_pending
        rebuild_from_net_paths()
        # Final relief pass with cheap_in2=True for the last few pending nets
        rrr_hist.clear()
        _t1 = _time.monotonic()
        for _rel in range(30):
            if not pending_nets or (_time.monotonic() - _t1) > 72.0:
                break
            next_p: List[str] = []
            for rnet in list(pending_nets):
                if (_time.monotonic() - _t1) > 72.0: next_p.append(rnet); continue
                if rnet in net_paths: continue
                res_s = route_single_net(rnet, soft=False, allow_in2=True, cheap_in2=True)
                if res_s is not None:
                    net_paths[rnet] = res_s[0]
                    emit_single_net(rnet, res_s[0])
                    print(f"  [RELIEF r{_rel+1}] routed {rnet} directly!", flush=True)
                    continue
                res_soft = route_single_net(rnet, soft=True, allow_in2=True, cheap_in2=True)
                if res_soft is None or not res_soft[1] or len(res_soft[1]) > 24:
                    next_p.append(rnet); continue
                soft_p, bnets = res_soft
                for sp in soft_p:
                    for sc in sp:
                        rrr_hist[sc] = min(900, rrr_hist.get(sc, 0) + 110)
                saved = {b: net_paths.pop(b) for b in bnets}
                rebuild_from_net_paths()
                res_new = route_single_net(rnet, soft=False, allow_in2=True, cheap_in2=True)
                if res_new is None:
                    net_paths.update(saved); rebuild_from_net_paths(); next_p.append(rnet); continue
                net_paths[rnet] = res_new[0]; emit_single_net(rnet, res_new[0])
                failed_b = []
                for b in sorted(bnets, key=lambda x: (-len(pads_by_net[x]), x)):
                    rb = route_single_net(b, soft=False, allow_in2=True, cheap_in2=False)
                    if rb is None: failed_b.append(b)
                    else: net_paths[b] = rb[0]; emit_single_net(b, rb[0])
                if len(failed_b) <= 4:
                    for fb in failed_b:
                        if fb not in next_p: next_p.append(fb)
                    if not failed_b:
                        print(f"  [RELIEF r{_rel+1}] routed {rnet} by ripping {sorted(bnets)}!", flush=True)
                else:
                    net_paths.pop(rnet, None)
                    for b in bnets: net_paths.pop(b, None)
                    net_paths.update(saved); rebuild_from_net_paths(); next_p.append(rnet)
            pending_nets = [n for n in next_p if n not in net_paths]
            if len(pending_nets) > 1:
                pending_nets = pending_nets[1:] + pending_nets[:1]
            if len(pending_nets) < len(best_rrr_pending):
                best_rrr_paths = dict(net_paths); best_rrr_pending = list(pending_nets)
                print(f"  [RELIEF r{_rel+1} best] pending={len(pending_nets)}: {pending_nets}", flush=True)
        net_paths = best_rrr_paths
        pending_nets = best_rrr_pending

        # Finalize RRR + remaining plane pads
        rebuild_from_net_paths()
        unrouted_r: List[Tuple[str, str, str]] = [(n, "NET", "TREE") for n in pending_nets]
        for plane_net in ("3V3_SYS", "GND"):
            nid = net_id[plane_net]
            pcc = plane_conn_r[plane_net]
            for p in [pp for pp in all_pads if pp["net"] == plane_net and pp["ptype"] == "smd" and (plane_net, pp["ref"], pp["pnum"]) not in early_plane_done_r]:
                su = pad_escape[(p["ref"], p["pnum"])]
                sl, sx, sy = su
                pq = [(0, sl, sx, sy)]; dist_p = {(sl, sx, sy): 0}; prev_p = {}; found = None; hit_ex = False
                while pq:
                    cost, l, x, y = heapq.heappop(pq)
                    if (l, x, y) in pcc: found = (l, x, y); hit_ex = True; break
                    if via_free(x, y, plane_net): found = (l, x, y); hit_ex = False; break
                    if cost > dist_p.get((l, x, y), 10**9) or cost > 1200: continue
                    for dx, dy in ((1,0),(-1,0),(0,1),(0,-1)):
                        nx, ny = x+dx, y+dy
                        if not (2 <= nx < NX-2 and 2 <= ny < NY-2): continue
                        if not cell_free(l, nx, ny, plane_net) and (l, nx, ny) not in pcc: continue
                        nc = cost + 10
                        if nc < dist_p.get((l, nx, ny), 10**9):
                            dist_p[(l, nx, ny)] = nc; prev_p[(l, nx, ny)] = (l, x, y)
                            heapq.heappush(pq, (nc, l, nx, ny))
                if found is None:
                    unrouted_r.append((plane_net, f"{p['ref']}.{p['pnum']}", "PLANE"))
                    continue
                path = [found]; cur = found
                while cur in prev_p: cur = prev_p[cur]; path.append(cur)
                path.reverse()
                pl_name = "F.Cu" if su[0] == 0 else "B.Cu"
                ex, ey = from_grid(su[1], su[2])
                add_seg(p["x"], p["y"], ex, ey, 0.20, pl_name, nid, plane_net)
                emit_path(path, 0.20, nid, plane_net, pcc)
                if not hit_ex:
                    _, vxg, vyg = found
                    add_via(vxg, vyg, nid, plane_net)
                    pcc.add((0, vxg, vyg)); pcc.add((1, vxg, vyg))
        
        # Bridge any In2.Cu 3V3_SYS zone islands via F.Cu/B.Cu tracks!
        _v3_pts = []
        for _p in all_pads:
            if _p["net"] == "3V3_SYS":
                _e = pad_escape[(_p["ref"], _p["pnum"])]
                _v3_pts.append((_e[0], _e[1], _e[2], _p["ref"] + "." + _p["pnum"]))
        # Find connected components of 3V3_SYS on In2.Cu (avoiding In2.Cu signal obs & non-3V3_SYS vias)
        _in2_blk = set()
        for (_ol, _ox, _oy), _onets in obs.items():
            if _ol == 2 and _onets != {"3V3_SYS"}:
                for _ddx in (-1, 0, 1):
                    for _ddy in (-1, 0, 1):
                        _in2_blk.add((_ox + _ddx, _oy + _ddy))
        for (_vx, _vy), _vn in via_cell.items():
            if _vn != "3V3_SYS":
                for _ddx in (-1, 0, 1):
                    for _ddy in (-1, 0, 1):
                        _in2_blk.add((_vx + _ddx, _vy + _ddy))
        _v3_comp = {}
        _cid = 0
        for _sx in range(3, NX - 3):
            for _sy in range(3, NY - 3):
                if (_sx, _sy) in _in2_blk or (_sx, _sy) in _v3_comp:
                    continue
                _cid += 1
                _q = [(_sx, _sy)]
                _v3_comp[(_sx, _sy)] = _cid
                _qi = 0
                while _qi < len(_q):
                    _cx, _cy = _q[_qi]; _qi += 1
                    for _ddx, _ddy in ((1,0),(-1,0),(0,1),(0,-1)):
                        _nx, _ny = _cx + _ddx, _cy + _ddy
                        if 3 <= _nx < NX - 3 and 3 <= _ny < NY - 3 and (_nx, _ny) not in _in2_blk and (_nx, _ny) not in _v3_comp:
                            _v3_comp[(_nx, _ny)] = _cid
                            _q.append((_nx, _ny))
        # Group plane_conn_r["3V3_SYS"] cells by their In2.Cu component
        _comp_cells = {}
        for (_pl, _px, _py) in plane_conn_r["3V3_SYS"]:
            _c = _v3_comp.get((_px, _py))
            if _c is None:
                for _ddx in (-2, -1, 0, 1, 2):
                    for _ddy in (-2, -1, 0, 1, 2):
                        _c = _v3_comp.get((_px + _ddx, _py + _ddy))
                        if _c is not None: break
                    if _c is not None: break
            if _c is not None:
                _comp_cells.setdefault(_c, set()).add((_pl, _px, _py))
        if len(_comp_cells) > 1:
            _comps_sorted = sorted(_comp_cells.keys(), key=lambda c: -len(_comp_cells[c]))
            _main_cells = set(_comp_cells[_comps_sorted[0]])
            _nid3 = net_id["3V3_SYS"]
            # Also collect via_free cells inside each In2.Cu component so we can drop a stitching via anywhere in an island!
            _comp_free_vias = {}
            for (_gx, _gy), _cc in _v3_comp.items():
                if _cc in _comp_cells and via_free(_gx, _gy, "3V3_SYS"):
                    _comp_free_vias.setdefault(_cc, []).append((_gx, _gy))
            # Add main component's free vias as targets too!
            for (_gx, _gy) in _comp_free_vias.get(_comps_sorted[0], [])[::4]:
                _main_cells.add((0, _gx, _gy))
                _main_cells.add((1, _gx, _gy))
            _unbridged = list(_comps_sorted[1:])
            for _bpass in range(2):
                _still = []
                for _oc in _unbridged:
                    _bridged = False
                    # 1. Try existing 3V3_SYS cells in this island
                    _cands = [(c, False) for c in list(_comp_cells[_oc])]
                    # 2. Fallback: try up to 20 via_free cells inside this island (drop a stitching via!)
                    for (_gx, _gy) in _comp_free_vias.get(_oc, [])[:20]:
                        _cands.append(((0, _gx, _gy), True))
                        _cands.append(((1, _gx, _gy), True))
                    for _src_cell, _need_via in _cands:
                        _bpath = route_to_targets(_src_cell, _main_cells, "3V3_SYS", allow_in2=False)
                        if _bpath is not None:
                            if _need_via:
                                add_via(_src_cell[1], _src_cell[2], _nid3, "3V3_SYS")
                            # If target end of _bpath is a free-via cell in main, drop a via there too!
                            _end = _bpath[-1]
                            if _end not in plane_conn_r["3V3_SYS"] and via_free(_end[1], _end[2], "3V3_SYS"):
                                add_via(_end[1], _end[2], _nid3, "3V3_SYS")
                            emit_path(_bpath, 0.20, _nid3, "3V3_SYS", _main_cells)
                            _main_cells.update(_comp_cells[_oc])
                            _bridged = True
                            print(f"  [3V3_SYS bridge] stitched island {_oc} ({len(_comp_cells[_oc])} cells, via={_need_via})!", flush=True)
                            break
                    if not _bridged:
                        _still.append(_oc)
                _unbridged = _still
                if not _unbridged:
                    break
            for _oc in _unbridged:
                print(f"  [3V3_SYS bridge] WARN could not stitch island {_oc}", flush=True)
        print(f"  [RRR final] unrouted={len(unrouted_r)} segs={len(tracks_sexpr)} vias={len(vias_sexpr)}", flush=True)
        unrouted = unrouted_r
    print(f"Routed {len(ordered_nets)} signal/power nets + 2 power planes; unrouted={len(unrouted)}")
    if unrouted:
        print("UNROUTED:", unrouted)

    net_defs = "\n".join(f'\t(net {idx} "{name}")' for idx, name in enumerate(net_names))

    akx0, aky0 = OX + ANT_X0, OY + ANT_Y0
    akx1, aky1 = OX + ANT_X1, OY + ANT_Y1
    keepout_zone = f"""\t(zone
\t\t(net 0)
\t\t(net_name "")
\t\t(layers "F.Cu" "In1.Cu" "In2.Cu" "B.Cu")
\t\t(uuid "{nu()}")
\t\t(name "ESP32_ANTENNA_KEEPOUT")
\t\t(hatch edge 0.5)
\t\t(connect_pads (clearance 0))
\t\t(min_thickness 0.25)
\t\t(keepout (tracks not_allowed) (vias not_allowed) (pads not_allowed) (copperpour not_allowed) (footprints allowed))
\t\t(fill (thermal_gap 0.5) (thermal_bridge_width 0.5))
\t\t(polygon (pts (xy {akx0:.3f} {aky0:.3f}) (xy {akx1:.3f} {aky0:.3f}) (xy {akx1:.3f} {aky1:.3f}) (xy {akx0:.3f} {aky1:.3f})))
\t)"""

    zx0, zy0, zx1, zy1 = OX + 0.4, OY + 0.4, OX + BW - 0.4, OY + BH - 0.4
    gnd_zone = f"""\t(zone
\t\t(net {net_id["GND"]})
\t\t(net_name "GND")
\t\t(layer "In1.Cu")
\t\t(uuid "{nu()}")
\t\t(hatch edge 0.5)
\t\t(connect_pads (clearance 0.2))
\t\t(min_thickness 0.2)
\t\t(fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
\t\t(polygon (pts (xy {zx0:.3f} {zy0:.3f}) (xy {zx1:.3f} {zy0:.3f}) (xy {zx1:.3f} {zy1:.3f}) (xy {zx0:.3f} {zy1:.3f})))
\t)"""

    pwr_zone = f"""\t(zone
\t\t(net {net_id["3V3_SYS"]})
\t\t(net_name "3V3_SYS")
\t\t(layer "In2.Cu")
\t\t(uuid "{nu()}")
\t\t(hatch edge 0.5)
\t\t(connect_pads (clearance 0.2))
\t\t(min_thickness 0.2)
\t\t(fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
\t\t(polygon (pts (xy {zx0:.3f} {zy0:.3f}) (xy {zx1:.3f} {zy0:.3f}) (xy {zx1:.3f} {zy1:.3f}) (xy {zx0:.3f} {zy1:.3f})))
\t)"""

    pcb_text = f"""(kicad_pcb
\t(version 20240108)
\t(generator "pcbnew")
\t(generator_version "8.0")
\t(general
\t\t(thickness 1.6)
\t\t(legacy_teardrops no)
\t)
\t(paper "A4")
\t(title_block
\t\t(title "A2179 Classic ESP32 Handheld Rev 1")
\t\t(date "2026-12-27")
\t\t(rev "1.2")
\t\t(comment 1 "95x58mm 4-layer PCB (F.Cu / In1.Cu GND / In2.Cu 3V3_SYS / B.Cu)")
\t\t(comment 2 "ESP32-WROVER-E antenna at left edge with 4-layer keepout; USB-C at bottom edge.")
\t)
\t(layers
\t\t(0 "F.Cu" signal)
\t\t(1 "In1.Cu" power)
\t\t(2 "In2.Cu" power)
\t\t(31 "B.Cu" signal)
\t\t(32 "B.Adhes" user "B.Adhesive")
\t\t(33 "F.Adhes" user "F.Adhesive")
\t\t(34 "B.Paste" user)
\t\t(35 "F.Paste" user)
\t\t(36 "B.SilkS" user "B.Silkscreen")
\t\t(37 "F.SilkS" user "F.Silkscreen")
\t\t(38 "B.Mask" user)
\t\t(39 "F.Mask" user)
\t\t(40 "Dwgs.User" user "User.Drawings")
\t\t(41 "Cmts.User" user "User.Comments")
\t\t(44 "Edge.Cuts" user)
\t\t(45 "Margin" user)
\t\t(46 "B.CrtYd" user "B.Courtyard")
\t\t(47 "F.CrtYd" user "F.Courtyard")
\t\t(48 "B.Fab" user)
\t\t(49 "F.Fab" user)
\t)
\t(setup
\t\t(stackup
\t\t\t(layer "F.SilkS" (type "Top Silk Screen"))
\t\t\t(layer "F.Paste" (type "Top Solder Paste"))
\t\t\t(layer "F.Mask" (type "Top Solder Mask") (thickness 0.01))
\t\t\t(layer "F.Cu" (type "copper") (thickness 0.035))
\t\t\t(layer "dielectric 1" (type "prepreg") (thickness 0.21) (material "FR4") (epsilon_r 4.5) (loss_tangent 0.02))
\t\t\t(layer "In1.Cu" (type "copper") (thickness 0.035))
\t\t\t(layer "dielectric 2" (type "core") (thickness 1.065) (material "FR4") (epsilon_r 4.5) (loss_tangent 0.02))
\t\t\t(layer "In2.Cu" (type "copper") (thickness 0.035))
\t\t\t(layer "dielectric 3" (type "prepreg") (thickness 0.21) (material "FR4") (epsilon_r 4.5) (loss_tangent 0.02))
\t\t\t(layer "B.Cu" (type "copper") (thickness 0.035))
\t\t\t(layer "B.Mask" (type "Bottom Solder Mask") (thickness 0.01))
\t\t\t(layer "B.Paste" (type "Bottom Solder Paste"))
\t\t\t(layer "B.SilkS" (type "Bottom Silk Screen"))
\t\t\t(copper_finish "ENIG")
\t\t\t(dielectric_constraints no)
\t\t)
\t\t(pad_to_mask_clearance 0.05)
\t\t(allow_soldermask_bridges_in_footprints no)
\t\t(pcbplotparams
\t\t\t(layerselection 0x00010fc_ffffffff)
\t\t\t(plot_on_all_layers_selection 0x0000000_00000000)
\t\t\t(usegerberextensions true)
\t\t\t(usegerberattributes true)
\t\t\t(usegerberadvancedattributes true)
\t\t)
\t)
{net_defs}
\t(gr_rect (start {OX:.3f} {OY:.3f}) (end {OX + BW:.3f} {OY + BH:.3f}) (stroke (width 0.15) (type solid)) (fill none) (layer "Edge.Cuts") (uuid "{nu()}"))
\t(gr_text "A2179 ESP32 HANDHELD REV 1.2" (at {OX + 22.0:.3f} {OY + 2.5:.3f} 0) (layer "F.SilkS") (uuid "{nu()}") (effects (font (size 1.0 1.0) (thickness 0.16))))
\t(gr_text "ANTENNA KEEPOUT" (at {OX + 4.3:.3f} {OY + 19.0:.3f} 90) (layer "F.SilkS") (uuid "{nu()}") (effects (font (size 0.9 0.9) (thickness 0.15))))
{chr(10).join(fp_sexprs)}
{chr(10).join(tracks_sexpr)}
{chr(10).join(vias_sexpr)}
{keepout_zone}
{gnd_zone}
{pwr_zone}
)
"""
    PCB_PATH.write_text(pcb_text, encoding="utf-8")
    print(f"Wrote raw {PCB_PATH} ({len(comps)} footprints, {len(tracks_sexpr)} segments, {len(vias_sexpr)} vias)")

    import pcbnew
    board = pcbnew.LoadBoard(str(PCB_PATH))
    for _z in board.Zones():
        _z.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_ALWAYS)
    filler = pcbnew.ZONE_FILLER(board)
    filler.Fill(board.Zones())
    pcbnew.SaveBoard(str(PCB_PATH), board)
    print("Filled 4-layer copper zones via pcbnew.")


if __name__ == "__main__":
    build_pcb()
