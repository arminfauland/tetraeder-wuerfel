"""Render ein Dreh-Video des Tetraeders mit eingravierten Buchstaben.

Erzeugt eine MP4-Datei in der sich der Tetraeder langsam um 360° dreht.
"""

import os
import numpy as np
import trimesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter

STL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tetrahedron.stl")
OUTPUT_GIF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tetrahedron.gif")
OUTPUT_MP4 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tetrahedron.mp4")

FRAMES = 120       # Anzahl Frames
DURATION_S = 8.0   # Video-Dauer in Sekunden
FPS = FRAMES / DURATION_S


def main():
    print("Lade STL...")
    mesh = trimesh.load(STL_FILE)
    vertices = np.array(mesh.vertices)
    faces = np.array(mesh.faces)

    # Zentrieren
    center = vertices.mean(axis=0)
    vertices -= center

    # Skalierung fuer schoene Darstellung
    max_extent = np.abs(vertices).max()

    print(f"Mesh: {len(vertices)} Vertices, {len(faces)} Faces")
    print(f"Rendere {FRAMES} Frames...")

    fig = plt.figure(figsize=(8, 8), facecolor='#1a1a2e')
    ax = fig.add_subplot(111, projection='3d', facecolor='#1a1a2e')

    def update(frame):
        ax.clear()
        ax.set_facecolor('#1a1a2e')

        # Rotation
        angle = frame * 360.0 / FRAMES
        elev = 20 + 15 * np.sin(np.radians(angle * 0.7))
        ax.view_init(elev=elev, azim=angle)

        # Faces zeichnen
        polys = []
        face_colors = []
        for face in faces:
            tri = vertices[face]
            polys.append(tri)

            # Einfache Beleuchtung basierend auf Flaechennormale
            normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            norm = np.linalg.norm(normal)
            if norm > 0:
                normal /= norm
            light_dir = np.array([0.3, 0.5, 0.8])
            light_dir /= np.linalg.norm(light_dir)
            intensity = max(0.3, min(1.0, abs(np.dot(normal, light_dir)) * 0.7 + 0.3))

            # Weisses PLA Farbe
            c = intensity
            face_colors.append((c, c * 0.98, c * 0.95, 1.0))

        collection = Poly3DCollection(polys, facecolors=face_colors,
                                       edgecolors=(0.3, 0.3, 0.35, 0.3),
                                       linewidths=0.3)
        ax.add_collection3d(collection)

        lim = max_extent * 1.2
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)
        ax.set_axis_off()

        if frame % 20 == 0:
            print(f"  Frame {frame}/{FRAMES}")

    # Animation
    anim = FuncAnimation(fig, update, frames=FRAMES, interval=1000 / FPS)

    # Versuche MP4, Fallback auf GIF
    try:
        writer = FFMpegWriter(fps=FPS, metadata={'title': 'Tetraeder A B C D'})
        anim.save(OUTPUT_MP4, writer=writer, dpi=150)
        print(f"\nGespeichert: {OUTPUT_MP4}")
    except Exception as e:
        print(f"\nMP4 fehlgeschlagen ({e}), erstelle GIF...")
        writer = PillowWriter(fps=FPS)
        anim.save(OUTPUT_GIF, writer=writer, dpi=100)
        print(f"Gespeichert: {OUTPUT_GIF}")

    plt.close()
    print("FERTIG!")


if __name__ == '__main__':
    main()
