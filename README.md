# RoboMotion 1.3 (3D Simple Edition)

Ein einfaches 3D-Roboter-Projekt: Der Roboter lernt laufen und kann jetzt auch greifen.

## Neu in 1.3
- `grasp_3d.py`: Greifen mit Tast- und Rutschsensor
  - misst die Position 10-mal statt einmal
  - drückt fester zu, sobald das Objekt rutscht
  - merkt einen Fehlgriff und versucht es bis zu 4-mal
  - hat eine deutlich höhere chance korrekt zu greifen
  - bei Fehlgriffen passt er sich in milisekunden an

Das Laufen ist unverändert. Greifen und Laufen sind noch zwei getrennte Teile.

## Starten
```bash
pip install -r requirements.txt
python grasp_3d.py      # Greifen testen
python train.py         # Laufen trainieren
python visualize_3d.py  # Laufweg als Bild speichern
```
