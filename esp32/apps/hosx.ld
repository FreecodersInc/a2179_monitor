/* Link layout for Handheld OS native Xtensa programs (HOSX).
 * Everything is linked at address 0. Code and literal pools go to the IRAM
 * segment, read-only data, data and bss go to DRAM segments. */
ENTRY(entry)
SECTIONS {
  . = 0;
  .iram : { *(.literal .literal.*) _hos_literals_end = .; *(.text .text.*) }
  . = ALIGN(4);
  .dram_ro : { *(.rodata .rodata.* .srodata .srodata.*) }
  . = ALIGN(4);
  .dram_data : { *(.data .data.* .sdata .sdata.*) }
  . = ALIGN(4);
  .dram_bss (NOLOAD) : { *(.bss .bss.* .sbss .sbss.*) *(COMMON) }
  . = ALIGN(4);
  /DISCARD/ : { *(.xt.* .xtensa.info .comment .eh_frame) }
}
