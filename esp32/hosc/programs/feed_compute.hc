// Pipes basic_compute.bas into basic.hos via stdout
int main() {
    char *prog =
    "10 REM Handheld OS BASIC Compute Test\n"
    "20 LET S = 0\n"
    "30 FOR I = 1 TO 10\n"
    "40 LET S = S + I\n"
    "50 NEXT I\n"
    "60 PRINT \"SUM=\"; S\n"
    "70 LET N = 6\n"
    "80 GOSUB 200\n"
    "90 PRINT \"FACT6=\"; F\n"
    "100 IF S = 55 THEN PRINT \"BASIC-OK\"\n"
    "110 END\n"
    "200 REM Factorial subroutine\n"
    "210 LET F = 1\n"
    "220 FOR K = 2 TO N\n"
    "230 LET F = F * K\n"
    "240 NEXT K\n"
    "250 RETURN\n";
    int n = 0;
    while (prog[n]) n++;
    hos_stdout_write(prog, n);
    return 0;
}
