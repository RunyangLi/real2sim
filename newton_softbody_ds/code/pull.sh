pullm() { { for f in "$@"; do echo "@@$f"; base64 -w0 "$f"; echo; done; head -c 70000 /dev/zero | tr '\0' '#'; } | /usr/bin/python3 ~/newton_softbody_ds/code/clip.py; }
