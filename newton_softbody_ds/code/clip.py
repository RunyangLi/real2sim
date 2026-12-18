import sys, gi
gi.require_version('Gtk', '3.0')
from gi.repository import Gtk, Gdk, GLib
txt = sys.stdin.read()
cb = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
cb.set_text(txt, -1); cb.store()
GLib.timeout_add(1500, Gtk.main_quit); Gtk.main()
print('clip chars', len(txt))
