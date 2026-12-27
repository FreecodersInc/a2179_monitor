// A2179 Classic ESP32 Handheld Rev 1 — Two-Part 3D-Printable Enclosure
// Matches handheld.kicad_pcb (95.0 x 58.0 x 1.6 mm) to the millimeter.
// Coordinate system: PCB lower-left corner is at (0, 0) in XY (X=0..95, Y=0..58).
// Note: KiCad Y runs top-to-bottom, so y_cad = 58.0 - y_kicad.

$fn = 48;

// Select part via -D 'PART="top"' | 'PART="bottom"' | 'PART="knob"' | 'PART="assembly"'
PART = "assembly";

// PCB dimensions
pcb_w = 95.0;
pcb_h = 58.0;
pcb_t = 1.6;

// Enclosure parameters
clr   = 0.6;      // radial clearance around PCB
wall  = 2.4;      // perimeter wall thickness
rad   = 4.5;      // outer corner radius
bot_t = 2.0;      // bottom floor thickness
top_t = 2.2;      // top face thickness

inner_w = pcb_w + 2 * clr;   // 96.2 mm
inner_h = pcb_h + 2 * clr;   // 59.2 mm
outer_w = inner_w + 2 * wall; // 101.0 mm
outer_h = inner_h + 2 * wall; // 64.0 mm

standoff_h = 9.5; // clears 7.5 mm LiPo battery + 2.0 mm bottom-side components
bot_shell_h = bot_t + standoff_h + pcb_t + 0.4; // 13.5 mm (split line just above PCB top)
top_shell_h = 7.5; // total assembled thickness = 21.0 mm

// Mounting holes (PCB-local, symmetric)
holes = [
    [3.5, 3.5],
    [91.5, 3.5],
    [3.5, 54.5],
    [91.5, 54.5]
];

// Feature positions in PCB-local OpenSCAD XY (y_cad = 58 - y_kicad)
epd_cx = 41.5;   epd_cy = 29.0;  // 2.9" display window center
epd_vw = 67.0;   epd_vh = 29.5;  // active viewing window
epd_mw = 79.5;   epd_mh = 37.2;  // inner module recess

enc_x  = 83.5;   enc_y  = 39.0;  // SW1 EC11 (KiCad y=19.0)
btn3_x = 83.5;   btn3_y = 22.0;  // SW3 Action (KiCad y=36.0)
btn2_x = 83.5;   btn2_y = 11.0;  // SW2 Back (KiCad y=47.0)
led_x  = 75.5;   led_y  = 4.5;   // D1 Status LED (KiCad y=53.5)
usbc_x = 47.5;                   // J1 USB-C at bottom edge (y=0)
jack_out_y = 26.5;               // J2 3.5mm TRS TAPE_OUT on B.Cu right edge (KiCad y=31.5)
jack_in_y  = 15.5;               // J4 3.5mm TRS TAPE_IN on B.Cu right edge (KiCad y=42.5)

// Helper: rounded rectangle extruded in Z, centered around PCB origin (0..pcb_w, 0..pcb_h)
module rbox(w, h, z, r) {
    ox = (pcb_w - w) / 2;
    oy = (pcb_h - h) / 2;
    hull() {
        translate([ox + r,     oy + r,     0]) cylinder(r = r, h = z);
        translate([ox + w - r, oy + r,     0]) cylinder(r = r, h = z);
        translate([ox + r,     oy + h - r, 0]) cylinder(r = r, h = z);
        translate([ox + w - r, oy + h - r, 0]) cylinder(r = r, h = z);
    }
}

// ============================================================================
// BOTTOM SHELL: Standoffs, Battery Pocket (54x38x7.5mm), USB-C Cutout, Mating Lip
// ============================================================================
module bottom_shell() {
    difference() {
        union() {
            // Outer shell body
            rbox(outer_w, outer_h, bot_shell_h, rad);
            // Raised mating lip around inner perimeter
            translate([0, 0, bot_shell_h])
                difference() {
                    rbox(inner_w + wall, inner_h + wall, 1.4, rad - wall/2);
                    translate([0, 0, -0.1])
                        rbox(inner_w, inner_h, 1.6, rad - wall);
                }
        }
        // Hollow interior cavity
        translate([0, 0, bot_t])
            rbox(inner_w, inner_h, bot_shell_h + 2.0, rad - wall);

        // USB-C port cutout on bottom wall (y = -clr - wall .. 0)
        // Centered at x = usbc_x, z = bot_t + standoff_h + pcb_t + 1.1 (sits on top of PCB)
        usbc_z = bot_t + standoff_h + pcb_t + 0.6;
        translate([usbc_x, -clr - wall - 1.0, usbc_z])
            rotate([-90, 0, 0])
                hull() {
                    translate([-3.0, 0, 0]) cylinder(r = 2.0, h = wall + 3.0);
                    translate([ 3.0, 0, 0]) cylinder(r = 2.0, h = wall + 3.0);
                }

        // Dual 3.5mm TRS audio jack cutouts on right wall (J2 TAPE_OUT & J4 TAPE_IN, B.Cu)
        jack_z = bot_t + standoff_h - 2.5;
        for (jy = [jack_out_y, jack_in_y]) {
            translate([pcb_w - 0.5, jy, jack_z])
                rotate([0, 90, 0])
                    cylinder(d = 6.6, h = clr + wall + 2.0);
        }
    }

    // 4x Internal M2.5 PCB standoffs with alignment pins/through-holes
    for (p = holes) {
        difference() {
            translate([p[0], p[1], bot_t - 0.1])
                cylinder(d = 5.6, h = standoff_h + 0.1);
            translate([p[0], p[1], -0.1])
                cylinder(d = 2.8, h = bot_t + standoff_h + 1.0);
        }
    }

    // LiPo battery pocket retaining walls (54 x 38 mm bay, 6.5 mm high ribs)
    // Positioned at x = 14..68, y = 10..48 (leaves clear space for mounting holes & JST-PH cable!)
    bx0 = 14.0; by0 = 10.0; bw = 54.0; bh = 38.0; rib_t = 1.6; rib_h = 6.5;
    // Left rib
    translate([bx0 - rib_t, by0, bot_t - 0.1]) cube([rib_t, bh, rib_h + 0.1]);
    // Bottom rib
    translate([bx0 - rib_t, by0 - rib_t, bot_t - 0.1]) cube([bw + 2*rib_t, rib_t, rib_h + 0.1]);
    // Top rib
    translate([bx0 - rib_t, by0 + bh, bot_t - 0.1]) cube([bw + 2*rib_t, rib_t, rib_h + 0.1]);
    // Right rib (with 12 mm center notch for JST-PH battery leads)
    translate([bx0 + bw, by0, bot_t - 0.1]) cube([rib_t, 13.0, rib_h + 0.1]);
    translate([bx0 + bw, by0 + bh - 13.0, bot_t - 0.1]) cube([rib_t, 13.0, rib_h + 0.1]);
}

// ============================================================================
// TOP SHELL: 2.9" Display Window, 2 Button Holes, Encoder Hole, LED Pinhole, Bosses
// ============================================================================
module top_shell() {
    difference() {
        // Outer top body (z = 0 at split plane, z = top_shell_h at outer front face)
        rbox(outer_w, outer_h, top_shell_h, rad);

        // Main inner cavity
        translate([0, 0, -0.1])
            rbox(inner_w, inner_h, top_shell_h - top_t + 0.1, rad - wall);

        // Mating groove at bottom rim to receive bottom_shell lip
        translate([0, 0, -0.1])
            rbox(inner_w + wall + 0.3, inner_h + wall + 0.3, 1.6, rad - wall/2 + 0.15);

        // 2.9" E-Ink Display Viewing Window (through top face)
        translate([epd_cx - epd_vw/2, epd_cy - epd_vh/2, top_shell_h - top_t - 0.5])
            cube([epd_vw, epd_vh, top_t + 1.0]);

        // Inner cradle recess for 2.9" display glass module (0.8 mm step inside top face)
        translate([epd_cx - epd_mw/2, epd_cy - epd_mh/2, top_shell_h - top_t - 0.8])
            cube([epd_mw, epd_mh, 0.9]);

        // Rotary encoder shaft / bushing hole (SW1)
        translate([enc_x, enc_y, top_shell_h - top_t - 0.5])
            cylinder(d = 7.6, h = top_t + 1.0);

        // Action button hole (SW3)
        translate([btn3_x, btn3_y, top_shell_h - top_t - 0.5])
            cylinder(d = 6.6, h = top_t + 1.0);

        // Back button hole (SW2)
        translate([btn2_x, btn2_y, top_shell_h - top_t - 0.5])
            cylinder(d = 6.6, h = top_t + 1.0);

        // Status LED light-pipe pinhole (D1)
        translate([led_x, led_y, top_shell_h - top_t - 0.5])
            cylinder(d = 2.2, h = top_t + 1.0);

        // Upper half clearance for USB-C plug shroud at split line
        translate([usbc_x, -clr - wall - 1.0, 0.6])
            rotate([-90, 0, 0])
                hull() {
                    translate([-3.0, 0, 0]) cylinder(r = 2.0, h = wall + 3.0);
                    translate([ 3.0, 0, 0]) cylinder(r = 2.0, h = wall + 3.0);
                }
    }

    // 4x Internal M2.5 screw bosses hanging from top face down to PCB top surface
    for (p = holes) {
        difference() {
            translate([p[0], p[1], 0.2])
                cylinder(d = 5.6, h = top_shell_h - top_t - 0.1);
            translate([p[0], p[1], 0.0])
                cylinder(d = 2.2, h = top_shell_h - top_t - 0.8);
        }
    }
}

// ============================================================================
// KNURLED ENCODER KNOB (for EC11 6mm D-shaft)
// ============================================================================
module encoder_knob() {
    difference() {
        union() {
            cylinder(d = 14.0, h = 9.5);
            for (a = [0 : 15 : 345]) {
                rotate([0, 0, a])
                    translate([6.8, 0, 0.6])
                        cylinder(d = 1.1, h = 8.3, $fn = 12);
            }
        }
        // D-shaft bore (6.2 mm dia, 7.5 mm deep)
        translate([0, 0, -0.1])
            difference() {
                cylinder(d = 6.2, h = 7.6);
                translate([1.8, -4.0, -0.1]) cube([4.0, 8.0, 8.0]);
            }
    }
}

if (PART == "bottom") {
    bottom_shell();
} else if (PART == "top") {
    // Flip top_shell face-down for flat support-free 3D printing!
    translate([0, pcb_h, top_shell_h]) rotate([180, 0, 0]) top_shell();
} else if (PART == "knob") {
    encoder_knob();
} else {
    bottom_shell();
    translate([0, 0, bot_shell_h + 0.2]) top_shell();
    translate([enc_x, enc_y, bot_shell_h + top_shell_h + 0.5]) encoder_knob();
}
