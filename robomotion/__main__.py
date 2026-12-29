"""Bedienung: python -m robomotion <befehl>"""

import argparse
import webbrowser


def main(argv=None):
    parser = argparse.ArgumentParser(prog="robomotion", description="RoboMotion 1.4")
    sub = parser.add_subparsers(dest="command")
    for name, text in (("demo", "Mission berechnen und im Browser ansehen"),
                       ("mission", "Mission berechnen, ohne den Browser zu öffnen")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--seed", type=int, default=1, help="andere Zahl = andere Welt")
        p.add_argument("--terrain", default="bumps", choices=["flat", "bumps", "steps", "ramp"])
        p.add_argument("--objects", type=int, default=3)
        p.add_argument("--obstacles", type=int, default=4)
        p.add_argument("--out", default="mission.html")
    sub.add_parser("walk", help="Laufen messen: mit und ohne Gelerntes")
    sub.add_parser("grasp", help="Greifen messen")
    p = sub.add_parser("train", help="Laufen neu lernen (braucht PyTorch)")
    p.add_argument("--iterations", type=int, default=300)
    p.add_argument("--out", help="Zieldatei (Standard: das mitgelieferte Modell)")
    args = parser.parse_args(argv)

    if args.command == "walk":
        from .evaluate import report
        report()
    elif args.command == "grasp":
        from .grasp import report
        report()
    elif args.command == "train":
        from .policy import DEFAULT_MODEL
        from .train import train
        train(iterations=args.iterations, out=args.out or DEFAULT_MODEL)
    else:
        from .mission import Mission
        from .viewer import build
        if args.command is None:
            args = parser.parse_args(["demo"])
        mission = Mission(args.seed, args.terrain, args.objects, args.obstacles)
        result = mission.run()
        print("\n".join(result["log"]))
        path = build(mission, args.out)
        print(f"3D-Ansicht: {path.resolve()}")
        if args.command == "demo":
            webbrowser.open(path.resolve().as_uri())


if __name__ == "__main__":
    main()
