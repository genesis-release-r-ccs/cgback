# CGBack terminal demo.
#
# Records the CLI backmapping output (gradient wordmark, live Braille spinner,
# and twin balanced summary panels) to assets/demo.gif.
# Needs `cgback` on your PATH and vhs (https://github.com/charmbracelet/vhs), then:
#
#     vhs assets/demo.tape

Output assets/demo.gif

Set Shell "bash"
Set FontFamily "DejaVu Sans Mono"
Set FontSize 16
Set Width 1016
Set Height 774
Set Padding 24
Set Theme "Catppuccin Mocha"

Hide
Type "cp tests/data/cg_1yiw.cif 1yiw_cg.cif && clear" Enter
Show

Type "cgback 1yiw_cg.cif -o 1yiw_aa.pdb -m M -d cuda --report 1yiw_aa.json"
Sleep 600ms
Enter
Sleep 4s

Hide
Type "rm -f 1yiw_cg.cif 1yiw_aa.pdb 1yiw_aa.json" Enter
Show
