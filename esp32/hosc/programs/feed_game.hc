// Pipes bk_arcade.bas (BK/ZX Starfield) into basic.hos via stdout
int main() {
    char *prog =
    "10 REM BK-0010 / ZX Spectrum Starfield Arcade\n"
    "20 CLS\n"
    "30 DRAW 2, 2, 292, 2\n"
    "40 DRAW 2, 124, 292, 2\n"
    "50 AT 10, 8, \"BK/ZX BASIC STARFIELD\"\n"
    "60 FOR I = 1 TO 24\n"
    "70 LET X = 8 + RND(280)\n"
    "80 LET Y = 22 + RND(76)\n"
    "90 PLOT X, Y\n"
    "100 PLOT X + 1, Y\n"
    "110 NEXT I\n"
    "120 LET S = 0\n"
    "130 LET P = 20\n"
    "140 FOR T = 1 TO 6\n"
    "150 LET P = P + 36\n"
    "160 DRAW P, 60, 14, 6\n"
    "170 LET S = S + T * 10\n"
    "180 IF T = 3 THEN GOSUB 300\n"
    "190 NEXT T\n"
    "200 AT 10, 106, \"SCORE:\"\n"
    "210 AT 66, 106, S\n"
    "220 SHOW\n"
    "230 PRINT \"BK-GAME SCORE=\"; S\n"
    "240 END\n"
    "300 REM Bonus beep subroutine\n"
    "310 BEEP 14\n"
    "320 LET S = S + 50\n"
    "330 RETURN\n";
    int n = 0;
    while (prog[n]) n++;
    hos_stdout_write(prog, n);
    return 0;
}
