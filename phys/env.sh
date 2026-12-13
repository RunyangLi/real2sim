export PYN=~/miniforge3/envs/newton/bin/python
export PHYS=~/r2s_pokeflex/phys
c(){ "$@" 2>&1 | tee /tmp/c.out | tail -n 25; /usr/bin/python3 $PHYS/clip.py < /tmp/c.out > /dev/null; }
pull () 
{ 
    { 
        base64 -w0 "$1";
        printf '\n';
        head -c 70000 /dev/zero | tr '\0' '#'
    } | /usr/bin/python3 clip.py
}
pullm () 
{ 
    { 
        for f in "$@";
        do
            echo "@@$f";
            base64 -w0 "$f";
            echo;
        done;
        head -c 70000 /dev/zero | tr '\0' '#'
    } | /usr/bin/python3 $PHYS/clip.py
}
