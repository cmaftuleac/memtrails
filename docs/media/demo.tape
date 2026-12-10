# The terminal clip in the README. Record from the repository's root with `vhs docs/media/demo.tape`, with a language
# model set for consolidation (MEMTRAILS_MODEL and an API key, see demo.ts). The waits (loading the embedding model,
# the language model reading) are cut.
Output docs/media/demo.gif

Set Shell bash
Set FontSize 15
Set Width 1000
Set Height 460
Set Padding 22
Set Theme "Catppuccin Mocha"
Set TypingSpeed 45ms
Set CursorBlink false

Hide
Type "export PS1='$ ' MEMTRAILS_NO_HELLO=1; cd docs/media; clear"
Enter
Show

Sleep 600ms
Type "npx tsx demo.ts"
Sleep 500ms
Enter
Sleep 800ms
Hide
Wait+Screen@60s /records/
Show
Sleep 1.2s
Wait+Screen@60s /young plants/
Sleep 4s
Hide
Wait+Screen@300s /concepts:/
Show
Sleep 12s
