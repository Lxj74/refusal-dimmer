#!/bin/sh
# Print the command like a prompt, then run one step. Used by record.sh.
printf '\033[1;37m$ python %s.py\033[0m\n\n' "$1"
exec python "$1.py"
