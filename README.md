# RoboMotion 1.5

**Neu in 1.5:** Münzjagd im Browser. Unter „Selbst steuern“ auf „Münzjagd“ drücken und in 60 Sekunden möglichst viele Münzen einsammeln.

Ein vierbeiniger Roboter, der **wirklich läuft**: Er kommt nur voran, weil seine Füße auf den
Boden drücken. Er lernt das saubere Laufen selbst, weicht Hindernissen aus, greift Objekte
mit einem Arm auf dem Rücken und trägt sie zum Sammelplatz.

![3D-Ansicht](docs/demo.png)

## Sofort ausprobieren (ohne Installation)

`docs/index.html` herunterladen und im Browser öffnen.

* **Mission ansehen:** der Roboter sammelt drei Objekte ein.
* **Selbst steuern:** auf den Boden klicken oder W A S D drücken. Du kannst ihn schubsen,
  den Untergrund wechseln und das Gelernte zum Vergleich ausschalten.
* Ziehen dreht die Kamera, das Mausrad zoomt.

## Mit Python

```bash
pip install -r requirements.txt            # nur NumPy
python -m robomotion demo                  # Mission berechnen und ansehen
python -m robomotion demo --seed 5 --terrain steps --objects 5
python -m robomotion walk                  # Laufen messen
python -m robomotion grasp                 # Greifen messen
python -m unittest discover -s tests       # Tests

pip install -r requirements-train.txt      # zusätzlich PyTorch
python -m robomotion train --out neu.npz   # selbst neu trainieren
```

Ein trainiertes Modell liegt bei, Training ist also nicht nötig.
Das Training (1024 Roboter gleichzeitig, 300 Runden) dauerte auf 4 Prozessorkernen knapp 3 Minuten.

## Neu gegenüber 1.3

| | 1.3 | 1.4 |
|---|---|---|
| Vorwärtskommen | entstand schon durch Wackeln der Gelenke | nur durch Bodenkontakt und Reibung |
| Roboter | vereinfachter Körper | 4 Beine, 12 Gelenke, Rumpf kann kippen und stürzen |
| Lernen | REINFORCE, ein Roboter | PPO, 1024 Roboter gleichzeitig |
| Laufen und Greifen | getrennt | ein zusammenhängender Ablauf |
| Umgebung | flach | uneben, Stufen, Rampe, Hindernisse |
| Ansicht | Bild mit Flugbahn | 3D im Browser, auch zum Selbststeuern |

## Wie gut läuft er?

Vergleich zwischen dem festen Trab-Muster allein und mit dem Gelernten
(je 64 Roboter, 6 Sekunden; „Tempof.“ = Abweichung in m/s, „Drehf.“ in rad/s):

```
Aufgabe                                     nur Trab-Muster            mit Gelerntem
                                      steht  Tempof. Drehf.    steht  Tempof. Drehf.
vorwärts 0,6 m/s (flat)                 100%    0.08   0.09      100%    0.02   0.13
schnell 0,8 m/s (flat)                   92%    0.13   0.14      100%    0.02   0.10
rückwärts 0,3 m/s (flat)                100%    0.12   0.08      100%    0.02   0.15
Kurve (flat)                            100%    0.09   0.18      100%    0.02   0.10
auf der Stelle drehen (flat)            100%    0.02   0.18      100%    0.02   0.13
vorwärts 0,6 m/s (bumps)                 86%    0.22   0.24      100%    0.05   0.11
schnell 0,8 m/s (bumps)                  59%    0.28   0.31      100%    0.06   0.11
rückwärts 0,3 m/s (bumps)               100%    0.12   0.09      100%    0.04   0.13
Kurve (bumps)                           100%    0.08   0.18      100%    0.03   0.10
auf der Stelle drehen (bumps)           100%    0.02   0.18      100%    0.02   0.13
Stufen                                  100%    0.16   0.19      100%    0.05   0.11
Rampe                                   100%    0.10   0.11      100%    0.07   0.11
Schubs mit 0,6 m/s                       95%    0.14   0.15      100%    0.03   0.14
```

Das Gelernte hält das Tempo deutlich genauer und bleibt auch dort stehen, wo das Muster allein
umfällt. Beim Drehfehler ist es nicht in jeder Aufgabe besser.

## Greifen

| Vorgehen | Erfolg |
|---|---|
| Einfacher Griff | 78 % |
| + mehrfach messen | 93 % |
| + Kraft bei Rutschen anpassen | 100 % (gerundet) |

In Testläufen der ganzen Mission wurden 240 von 240 Objekten abgeliefert (20 Welten je Untergrund).

## Was vereinfacht ist

Die Zahlen gelten nur für diese Simulation, nicht für einen echten Roboter.

* Die Beine und der Arm haben keine Masse; getragene Objekte beeinflussen das Gleichgewicht nicht.
* Rumpf und Arm stoßen nirgends an. Hindernisse werden nur umplant, nicht berechnet.
* Der Roboter kennt seine Position und die Hindernisse genau. Nur die Objektposition hat Messfehler.
* Beim Stehen wird das Gelernte abgeschaltet, damit er ruhig steht.

## Aufbau

| Datei | Inhalt |
|---|---|
| `robomotion/physics.py` | Körper, Beine, Bodenkontakt |
| `robomotion/env.py` | Trab-Muster und Lern-Umgebung |
| `robomotion/train.py` | PPO-Training |
| `robomotion/mission.py` | Suchen, hinlaufen, greifen, abliefern |
| `robomotion/planner.py` | Wegfindung um Hindernisse (A*) |
| `robomotion/arm.py`, `grasp.py` | Greifarm und Sensorregeln |
| `robomotion/web/viewer.html` | 3D-Ansicht und Browser-Simulation |
