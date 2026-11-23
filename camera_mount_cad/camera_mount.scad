// =====================================================================
//  Camera Mounting - MAPIR Survey3W sensor pod for Zauberzeug Field Friend
//  Parametric OpenSCAD model. All dimensions in mm.
//
//  Frame (rover): +X = driving direction (front), +Y = towards rover centre,
//                 -Y = outwards (towards the vine row), +Z = up.
//  Origin       : riser axis, on the top surface of the front crossbar.
//
//  Designed around the hardware on hand:
//    1x M6 button-head bolt  -> base to the existing threaded hole in the crossbar
//    6x M5 x 40 bolts (8.8)  -> 2 base-riser, 2 riser-head, 1 pivot, 1 tilt lock
//    4x pan-head screws 14 mm (thread ~M4, head ~7 mm) -> rear cap to pod
//  NO nuts or inserts: every screw threads into a printed tapping (pilot) hole.
//
//  Printer: Anycubic Kobra 2 Neo (220 x 220 x 250), PLA.
//  Select the part with `part` (or -D 'part="riser"').
// =====================================================================

/* [Output] */
part = "assembly"; // [assembly, base, riser, head, pod, cap, print_all]

/* [Rover crossbar - measured] */
arch_h         = 685;   // crossbar top above ground
crossbar_w     = 100;   // crossbar top width along X
bolt_from_end  = 55;    // M6 hole centre from the open outer end of the crossbar
bolt_from_side = 25;    // M6 hole centre from the front edge
bolt_side      = 1;     // +1 = front edge (+X), -1 = rear
arch_tube      = 40;    // post depth, for the reference model only

/* [Hardware on hand] */
// M6 button head into the crossbar
arch_bolt_d      = 6.6;
arch_bolt_head_d = 12;    // button head + clearance
arch_under_head  = 6;     // plastic under the head (M6 bolt must be >= this + ~6 mm)
// M5 x 40 bolts (8.8)
b_c      = 5.5;           // M5 clearance
b_tap    = 4.2;           // M5 tapping hole in PLA (bolt cuts its own thread)
b_head_d = 9.5;           // M5 head diameter (+clearance)
b_len    = 40;
// pan-head screws, 14 mm long (rear cap) - MEASURE THE THREAD, not the head
pan_d     = 4;            // thread diameter (head ~7 mm -> M4)
pan_c     = pan_d + 0.5;  // clearance in the cap
pan_tap   = pan_d - 0.8;  // tapping hole in the pod tabs
pan_len   = 14;

/* [Camera tilt] */
tilt     = 10;   // + = optical axis tilted up
tilt_min = -10;
tilt_max = 20;

/* [Base] */
plate_t  = 10;
base_len = 140;  // along the crossbar (Y), from its outer end inwards
ped_h    = 24;   // pedestal on the plate; sized so 40 mm bolts never reach the steel
bolt_off = 17;   // M6 arch-bolt X offset from riser axis
lip_h    = 15;   // lip over the open crossbar end (anti-swivel)
lip_t    = 4;
fin_t    = 6;

/* [Riser] */
riser_w  = 50;   // square box section
riser_t  = 3;    // wall
riser_L  = 90;   // overall incl. flanges -> sets lens height
fl       = 78;   // flange size (square)
fl_t     = 8;    // flange thickness
bolt_r   = 31;   // flange bolt position (x = y = +-bolt_r, one diagonal)

/* [Tilt head] */
ear_t    = 6;
ear_r    = 27;
pivot_h  = 20;   // pivot above head flange
slot_r   = 20;   // lock-bolt radius about pivot

/* [Camera pod] */
cam_w    = 59;   // Survey3W width  (X)
cam_h    = 41.5; // Survey3W height (Z)
cam_d    = 36;   // Survey3W depth  (Y)
cclr     = 0.6;
pw       = 2.5;
pod_r    = 4;
tongue_t = 12;
tclr     = 0.4;
tongue_len = 42; // pivot -> pod bottom
lens_d   = 22;   // check against your camera
lens_dx  = 0;
lens_dz  = 0;
hood_len = 8;
hood_flare = 52;
tab      = 12;   // rear-cap screw tabs (cube size)

/* [Misc] */
cable_d  = 10;
cable_y  = 12;

$fn = 64;

// ---------------- derived ----------------
xc      = bolt_side*(bolt_off + bolt_from_side - crossbar_w/2); // crossbar centre X rel. riser axis
pod_ow  = cam_w + 2*cclr + 2*pw;
pod_od  = cam_d + 2*cclr + 2*pw;
pod_oh  = cam_h + 2*cclr + 2*pw;
ped_top = plate_t + ped_h;
pivot_z = ped_top + riser_L + fl_t + pivot_h;
cam_cz  = tongue_len + pw + cclr + cam_h/2;
lens_height = arch_h + pivot_z + cam_cz + lens_dz;
bolt_A = [[bolt_r, bolt_r], [-bolt_r, -bolt_r]];   // head -> riser top (into riser columns)
bolt_B = [[bolt_r, -bolt_r], [-bolt_r, bolt_r]];   // riser bottom flange -> base pedestal
col_d  = 13;                                        // riser corner columns (tapping bosses)

assert(bolt_off + arch_bolt_head_d/2 < fl/2 - 2, "arch bolt pocket too close to pedestal edge");
assert(abs(xc) + fl/2 <= crossbar_w/2 + 0.01, "pedestal overhangs the crossbar");
assert(bolt_r - b_head_d/2 > riser_w/2, "flange bolt heads hit the riser wall");
assert(fl_t + ped_top - 2 >= b_len, "40 mm base bolts would reach the steel crossbar");
assert(b_len - fl_t <= riser_L - 4, "riser-head bolts would exit the riser columns");
assert(ear_t + tclr + tongue_t >= 15, "pivot/lock thread engagement in the tongue too short");
assert(pan_len - 3 <= tab, "pan screws longer than the pod tabs");
echo(str("Lens height above ground at tilt 0: ", lens_height, " mm"));

// ---------------- helpers ----------------
module fin(len, h, t) {
    if (len > 3) rotate([90,0,0]) linear_extrude(t, center=true) polygon([[0,0],[len,0],[0,h]]);
}
module hexagon(af, h) { cylinder(d=af/cos(30), h=h, $fn=6); }
module rbox(x, y, z, r) {
    hull() for (i=[-1,1], j=[-1,1]) translate([i*(x/2-r), j*(y/2-r), 0]) cylinder(r=r, h=z);
}
module in_yz(t) { rotate([90,0,90]) linear_extrude(t) children(); }
module holes_at(pts, d, h, z=-1) { for (p=pts) translate([p[0], p[1], z]) cylinder(d=d, h=h); }

// ---------------- 1. base ----------------
module base() {
    y0 = -bolt_from_end;  y1 = y0 + base_len;
    xf = xc + crossbar_w/2;  xr = xc - crossbar_w/2;
    difference() {
        union() {
            translate([xr, y0, 0]) cube([crossbar_w, base_len, plate_t]);
            translate([-fl/2, -fl/2, 0]) cube([fl, fl, ped_top]);
            translate([0,  fl/2, plate_t]) rotate([0,0,90])  fin(y1 - fl/2, ped_h, fin_t);
            translate([0, -fl/2, plate_t]) rotate([0,0,-90]) fin(-y0 - fl/2, ped_h, fin_t);
            translate([ fl/2, 0, plate_t]) fin(xf - fl/2, ped_h, fin_t);
            translate([-fl/2, 0, plate_t]) mirror([1,0,0]) fin(-xr - fl/2, ped_h, fin_t);
            translate([xr, y0 - lip_t, -lip_h]) cube([crossbar_w, lip_t, lip_h + plate_t]);
        }
        // M6 arch bolt: deep counterbore from the pedestal top (fit before the riser)
        translate([bolt_side*bolt_off, 0, 0]) {
            translate([0,0,-1]) cylinder(d=arch_bolt_d, h=ped_top+2);
            translate([0,0,arch_under_head]) cylinder(d=arch_bolt_head_d, h=ped_top);
        }
        // riser bolts: tapping holes, blind (tip stops 2 mm above the steel)
        holes_at(bolt_B, b_tap, ped_top, 2);
    }
}

// ---------------- 2. riser (box with flanges) ----------------
module riser() {
    mid = riser_L/2;
    difference() {
        union() {
            difference() {
                translate([-riser_w/2, -riser_w/2, 0]) cube([riser_w, riser_w, riser_L]);
                translate([-riser_w/2+riser_t, -riser_w/2+riser_t, -1])
                    cube([riser_w-2*riser_t, riser_w-2*riser_t, riser_L+2]);
            }
            translate([-fl/2, -fl/2, 0]) cube([fl, fl, fl_t]);
            translate([-fl/2, -fl/2, riser_L - fl_t]) cube([fl, fl, fl_t]);
            translate([-riser_w/2, -riser_w/2, mid - riser_t/2]) cube([riser_w, riser_w, riser_t]);
            // full-height corner columns on diagonal A: tapping bosses for the head bolts
            for (p=bolt_A) translate([p[0], p[1], 0]) cylinder(d=col_d, h=riser_L);
            for (p=bolt_A) hull() {   // tie each column to the box corner
                translate([p[0], p[1], 0]) cylinder(d=6, h=riser_L);
                translate([sign(p[0])*(riser_w/2-2), sign(p[1])*(riser_w/2-2), 0]) cylinder(d=6, h=riser_L);
            }
            // 45 deg ribs under the top flange (print support + stiffness); +Y side left free for the cable
            for (a=[0,180,270]) rotate([0,0,a])
                translate([riser_w/2, 0, riser_L - fl_t])
                    mirror([0,0,1]) fin((fl - riser_w)/2, (fl - riser_w)/2, fin_t);
        }
        holes_at(bolt_A, b_tap, b_len - fl_t + 2, riser_L - (b_len - fl_t) - 1); // head bolts thread in from the top
        holes_at(bolt_B, b_c, fl_t + 2);                       // bottom flange clearance
        holes_at(bolt_B, b_head_d + 1, fl_t + 2, riser_L - fl_t - 1); // tool/bolt access through the top flange
        translate([0, cable_y, -1]) cylinder(d=cable_d, h=mid + 2);
        // cable entry/exit slots in the inner (+Y) wall
        for (z=[fl_t + 6, riser_L - fl_t - 22])
            translate([-6, riser_w/2 - riser_t - 1, z]) cube([12, riser_t+2, 15]);
    }
}

// ---------------- 3. tilt head ----------------
module ear2d() {
    difference() {
        hull() {
            translate([-fl/2 + 8, 0]) square([fl - 16, 1]);
            translate([0, pivot_h]) circle(r=ear_r);
        }
        translate([0, pivot_h]) circle(d=b_c);
        for (a=[tilt_min : 1 : tilt_max-1]) hull() {
            translate([slot_r*sin(a),   pivot_h + slot_r*cos(a)])   circle(d=b_c);
            translate([slot_r*sin(a+1), pivot_h + slot_r*cos(a+1)]) circle(d=b_c);
        }
    }
}
module head() {
    difference() {
        union() {
            translate([-fl/2, -fl/2, 0]) cube([fl, fl, fl_t]);
            for (x=[tongue_t/2 + tclr, -(tongue_t/2 + tclr) - ear_t])
                translate([x, 0, fl_t]) in_yz(ear_t) ear2d();
        }
        holes_at(bolt_A, b_c, fl_t + 2);
        holes_at(bolt_B, b_head_d + 1, fl_t + 2);   // access to the base bolts
    }
}

// ---------------- 4. camera pod (local origin = pivot) ----------------
module tongue2d() {
    difference() {
        hull() {
            circle(r=12);
            translate([-(pod_od/2 + hood_len), tongue_len - 1]) square([pod_od + hood_len, 1]);
        }
        circle(d=b_tap);                       // pivot bolt threads into the tongue
        translate([0, slot_r]) circle(d=b_tap); // lock bolt threads into the tongue
    }
}
module cap_tab_pts() {
    for (i=[-1,1], k=[0,1])
        translate([i*(pod_ow/2 + tab/2 - 2), pod_od/2 - tab/2, tongue_len + tab/2 + k*(pod_oh - tab)]) children();
}
module pod() {
    zc = cam_cz;
    difference() {
        union() {
            translate([0, 0, tongue_len]) rbox(pod_ow, pod_od, pod_oh, pod_r);
            translate([-tongue_t/2, 0, 0]) in_yz(tongue_t) tongue2d();
            translate([lens_dx, -pod_od/2, zc + lens_dz]) rotate([90,0,0])
                rbox(min(pod_ow, lens_d + 2*hood_len*tan(hood_flare) + 6),
                     min(pod_oh, lens_d + 2*hood_len*tan(hood_flare) + 6), hood_len, pod_r);
            cap_tab_pts() cube([tab, tab, tab], center=true);
        }
        translate([-(cam_w/2+cclr), -pod_od/2 + pw, tongue_len + pw])
            cube([cam_w + 2*cclr, pod_od, cam_h + 2*cclr]);
        translate([lens_dx, -pod_od/2 + pw + 0.01, zc + lens_dz]) rotate([90,0,0]) {
            cylinder(d=lens_d, h=pw + 0.02);
            translate([0,0,pw]) cylinder(d1=lens_d, d2=lens_d + 2*hood_len*tan(hood_flare), h=hood_len + 0.02);
        }
        // pan-screw tapping holes, blind from the rear face
        cap_tab_pts() translate([0, tab/2 + 0.01, 0]) rotate([90,0,0]) cylinder(d=pan_tap, h=pan_len - 3 + 0.5);
        for (i=[-2:2]) translate([i*10 - 2, -pod_od/2 + 8, tongue_len + pod_oh - pw - 1])
            cube([4, pod_od - 16, pw + 2]);
    }
}

// ---------------- 5. rear cap ----------------
module rear_cap() {
    t = 3;
    difference() {
        translate([0, pod_od/2, tongue_len]) rotate([-90,0,0]) translate([0, -pod_oh/2, 0])
            rbox(pod_ow + 2*tab - 4, pod_oh, t, pod_r);
        translate([-(cam_w - 16)/2, pod_od/2 - 1, tongue_len + pw + 7]) cube([cam_w - 16, t + 2, cam_h - 14]);
        cap_tab_pts() translate([0, tab/2 - 1, 0]) rotate([-90,0,0]) cylinder(d=pan_c, h=t + 2);
    }
}

// ---------------- assembly ----------------
module camera_dummy() {
    color("orange", 0.8) translate([-cam_w/2, -cam_d/2, tongue_len + pw + cclr]) cube([cam_w, cam_d, cam_h]);
}
module assembly() {
    color("silver", 0.5) {
        translate([xc - crossbar_w/2, -bolt_from_end, -arch_tube]) cube([crossbar_w, 400, arch_tube]);
        translate([xc - crossbar_w/2, -bolt_from_end, -250]) cube([crossbar_w, arch_tube, 250]);
    }
    color("SteelBlue") base();
    color("LightSteelBlue") translate([0,0,ped_top]) riser();
    color("SteelBlue") translate([0,0,ped_top + riser_L]) head();
    translate([0,0,pivot_z]) rotate([-tilt,0,0]) {
        color("SkyBlue") pod();
        color("SteelBlue") rear_cap();
        camera_dummy();
    }
}

// ---------------- print layouts ----------------
module print_base()  { translate([0,0,bolt_from_end + lip_t]) rotate([90,0,0]) base(); } // lip face on bed
module print_riser() { riser(); }                     // upright, bottom flange on bed
module print_head()  { head(); }
module print_pod()   { translate([0,0,pod_od/2 + hood_len]) rotate([90,0,0]) translate([0,0,-cam_cz]) pod(); }
module print_cap()   { translate([0,0,pod_od/2 + 3]) rotate([-90,0,0]) translate([0,0,-tongue_len]) rear_cap(); }

if      (part == "assembly")  assembly();
else if (part == "base")      print_base();
else if (part == "riser")     print_riser();
else if (part == "head")      print_head();
else if (part == "pod")       print_pod();
else if (part == "cap")       print_cap();
else if (part == "print_all") {
    print_base();
    translate([0, 130, 0])   print_riser();
    translate([140, 0, 0])   print_head();
    translate([140, 130, 0]) print_pod();
    translate([0, 240, 0])   print_cap();
}
