"""Minimal Tacview ACMI 2.2 text writer."""


class AcmiWriter:
    COLORS = ("Blue", "Red")

    def __init__(self, path, names=("P1", "P2"), every=6):
        self.f = open(path, "w", encoding="utf-8", newline="\n")
        self.names, self.every = names, every
        self.f.write("FileType=text/acmi/tacview\nFileVersion=2.2\n0,ReferenceTime=2026-11-07T00:00:00Z\n")

    def frame(self, n, t, poses):
        if n % self.every:
            return
        self.f.write(f"#{t:.3f}\n")
        for i, (lon, lat, alt, r, p, y) in enumerate(poses):
            extra = f",Name=F-16C,Color={self.COLORS[i]},CallSign={self.names[i]}" if n == 0 else ""
            self.f.write(f"{i + 1:X}01,T={lon:.7f}|{lat:.7f}|{alt:.1f}|{r:.1f}|{p:.1f}|{y:.1f}{extra}\n")

    def message(self, t, text):
        self.f.write(f"#{t:.3f}\n0,Event=Message|{text}\n")

    def close(self):
        self.f.close()
