"""Tetraeder-Wuerfel mit eingravierten Buchstaben A, B, C, D.

Generiert einen regulaeren Tetraeder (40mm Kante) als STL
mit je einem Buchstaben pro Dreiecksflaeche, 1mm tief eingraviert.

Font: Arial Bold
"""

import os
import math
import numpy as np
from fontTools.ttLib import TTFont
from fontTools.pens.recordingPen import RecordingPen
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union
import mapbox_earcut
import trimesh

# === KONFIGURATION ===
EDGE_LENGTH_MM = 40.0
ENGRAVE_DEPTH_MM = 1.0
LETTER_HEIGHT_MM = 14.0  # ~40% der Dreieckshoehe (34.6mm)
FONT_PATH = r"C:\Windows\Fonts\arialbd.ttf"
LETTERS = ['A', 'B', 'C', 'D']
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "tetrahedron.stl")


def create_tetrahedron(edge):
    """Regulaerer Tetraeder mit gegebener Kantenlaenge.
    Boden zentriert auf XY-Ebene."""
    h_tri = edge * math.sqrt(3) / 2  # Hoehe gleichseitiges Dreieck
    h_tet = edge * math.sqrt(2.0 / 3.0)  # Hoehe Tetraeder

    # Schwerpunkt des Bodendreiecks bei (0,0)
    v0 = np.array([-edge / 2, -h_tri / 3, 0])
    v1 = np.array([edge / 2, -h_tri / 3, 0])
    v2 = np.array([0, 2 * h_tri / 3, 0])
    v3 = np.array([0, 0, h_tet])

    vertices = np.array([v0, v1, v2, v3])
    # Flaechen mit nach aussen zeigenden Normalen
    faces = np.array([
        [0, 2, 1],  # Boden (Normale nach unten) -> D
        [0, 1, 3],  # Vorne -> A
        [1, 2, 3],  # Rechts -> C
        [0, 3, 2],  # Links -> B
    ])
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def extract_glyph_polygon(font, char):
    """Extrahiere Buchstaben-Kontur als Shapely-Polygon."""
    cmap = font.getBestCmap()
    glyph_set = font.getGlyphSet()
    glyph_name = cmap.get(ord(char))
    if glyph_name is None:
        raise ValueError(f"Glyph fuer '{char}' nicht im Font")

    pen = RecordingPen()
    glyph_set[glyph_name].draw(pen)

    contours = []
    current = []

    def bezier_points(pts, steps=32):
        """Kubische Bezier-Kurve auswerten."""
        result = []
        for i in range(steps + 1):
            t = i / steps
            if len(pts) == 3:  # Quadratisch
                p = ((1 - t) ** 2 * np.array(pts[0]) +
                     2 * (1 - t) * t * np.array(pts[1]) +
                     t ** 2 * np.array(pts[2]))
            elif len(pts) == 4:  # Kubisch
                p = ((1 - t) ** 3 * np.array(pts[0]) +
                     3 * (1 - t) ** 2 * t * np.array(pts[1]) +
                     3 * (1 - t) * t ** 2 * np.array(pts[2]) +
                     t ** 3 * np.array(pts[3]))
            else:
                continue
            result.append(tuple(p))
        return result

    for op, args in pen.value:
        if op == 'moveTo':
            if current and len(current) >= 3:
                contours.append(current)
            current = [args[0]]
        elif op == 'lineTo':
            current.append(args[0])
        elif op == 'qCurveTo':
            pts = [current[-1]] + list(args)
            current.extend(bezier_points(pts, 32)[1:])
        elif op == 'curveTo':
            pts = [current[-1]] + list(args)
            current.extend(bezier_points(pts, 32)[1:])
        elif op == 'closePath' or op == 'endPath':
            if current and len(current) >= 3:
                contours.append(current)
            current = []

    if not contours:
        raise ValueError(f"Keine Konturen fuer '{char}'")

    # Polygone erstellen, nach Containment sortieren
    polygons = []
    for c in contours:
        p = Polygon(c)
        if p.is_valid and p.area > 0:
            polygons.append(p)

    if not polygons:
        raise ValueError(f"Keine gueltigen Polygone fuer '{char}'")

    # Groesstes Polygon = Aussen, kleinere = Loecher oder weitere Aussen
    polygons.sort(key=lambda p: p.area, reverse=True)

    result = polygons[0]
    for p in polygons[1:]:
        if result.contains(p):
            result = result.difference(p)
        else:
            result = result.union(p)

    return result


def polygon_to_2d_coords(polygon):
    """Shapely Polygon zu numpy Arrays (vertices, faces via earcut)."""
    if isinstance(polygon, MultiPolygon):
        all_verts = []
        all_faces = []
        offset = 0
        for geom in polygon.geoms:
            v, f = polygon_to_2d_coords(geom)
            all_faces.append(f + offset)
            all_verts.append(v)
            offset += len(v)
        return np.vstack(all_verts), np.vstack(all_faces)

    coords = list(polygon.exterior.coords[:-1])
    holes = []
    hole_indices = []
    for interior in polygon.interiors:
        hole_indices.append(len(coords))
        hole_coords = list(interior.coords[:-1])
        coords.extend(hole_coords)

    coords_2d = np.array(coords, dtype=np.float64).reshape(-1, 2)
    # Kumulative End-Indices
    ring_ends = [len(polygon.exterior.coords) - 1]
    for h in polygon.interiors:
        ring_ends.append(ring_ends[-1] + len(h.coords) - 1)
    rings = np.array(ring_ends, dtype=np.uint32)

    tri_indices = mapbox_earcut.triangulate_float64(coords_2d, rings)
    faces = tri_indices.reshape(-1, 3)
    vertices = coords_2d

    return vertices, faces


def engrave_letter_on_face(tet_mesh, face_verts, char, font):
    """Graviert einen Buchstaben auf eine Tetraeder-Flaeche.

    Returns: trimesh.Trimesh der Gravur-Extrusion (zum Subtrahieren).
    """
    va, vb, vc = face_verts

    # Flaechennormale (nach aussen)
    normal = np.cross(vb - va, vc - va)
    normal = normal / np.linalg.norm(normal)

    # Schwerpunkt
    center = (va + vb + vc) / 3.0

    # Lokales 2D-Koordinatensystem auf der Flaeche
    # u-Achse: entlang einer Kante
    u_axis = vb - va
    u_axis = u_axis / np.linalg.norm(u_axis)
    # v-Achse: senkrecht zu u und normal
    v_axis = np.cross(normal, u_axis)
    v_axis = v_axis / np.linalg.norm(v_axis)

    # "Oben" fuer den Buchstaben: Richtung von Schwerpunkt zur
    # gegenueberliegenden Kante (Mittelpunkt von va-vb fuer vc, etc.)
    # Wir wollen dass der Buchstabe aufrecht steht wenn man die Flaeche anschaut
    # "Oben" = Richtung zum Vertex gegenueber der Basis-Kante
    edge_mid = (va + vb) / 2.0
    up_dir_3d = vc - edge_mid
    # Projiziere auf die Flaechenebene
    up_2d = np.array([np.dot(up_dir_3d, u_axis), np.dot(up_dir_3d, v_axis)])
    up_2d = up_2d / np.linalg.norm(up_2d)

    # Buchstaben-Polygon extrahieren
    glyph = extract_glyph_polygon(font, char)
    gb = glyph.bounds  # (minx, miny, maxx, maxy)
    glyph_w = gb[2] - gb[0]
    glyph_h = gb[3] - gb[1]
    glyph_cx = (gb[0] + gb[2]) / 2
    glyph_cy = (gb[1] + gb[3]) / 2

    # Skalierung: Buchstabenhoehe -> LETTER_HEIGHT_MM
    scale = LETTER_HEIGHT_MM / glyph_h

    # 2D-Vertices des Buchstabens (zentriert auf Ursprung)
    verts_2d, faces_2d = polygon_to_2d_coords(glyph)
    verts_2d = (verts_2d - np.array([glyph_cx, glyph_cy])) * scale

    # Rotation: Buchstaben-"oben" (0,1) auf up_2d ausrichten
    angle = math.atan2(up_2d[0], up_2d[1])  # Winkel von (0,1) zu up_2d
    cos_a = math.cos(-angle)
    sin_a = math.sin(-angle)
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    verts_2d = verts_2d @ rot.T

    # 2D -> 3D auf der Flaeche, zentriert im Schwerpunkt
    verts_3d_front = np.zeros((len(verts_2d), 3))
    verts_3d_back = np.zeros((len(verts_2d), 3))
    for i, (u, v) in enumerate(verts_2d):
        p = center + u * u_axis + v * v_axis
        verts_3d_front[i] = p + normal * 0.1  # leicht ueber der Flaeche
        verts_3d_back[i] = p - normal * ENGRAVE_DEPTH_MM  # nach innen

    # Mesh bauen: Vorderseite, Rueckseite, Seitenwaende
    n = len(verts_2d)
    all_verts = np.vstack([verts_3d_front, verts_3d_back])  # 0..n-1 front, n..2n-1 back

    all_faces = []

    # Vorderseite (Normalen nach aussen)
    for f in faces_2d:
        all_faces.append([f[0], f[1], f[2]])

    # Rueckseite (Normalen nach innen = umgekehrt)
    for f in faces_2d:
        all_faces.append([f[2] + n, f[1] + n, f[0] + n])

    # Seitenwaende: Kanten des Polygons verbinden front <-> back
    # Polygon-Kanten aus exterior + holes
    def get_edges(polygon):
        edges = []
        ext = list(polygon.exterior.coords[:-1])
        for i in range(len(ext)):
            edges.append((i, (i + 1) % len(ext)))
        offset = len(ext)
        for interior in polygon.interiors:
            hole = list(interior.coords[:-1])
            for i in range(len(hole)):
                edges.append((offset + i, offset + (i + 1) % len(hole)))
            offset += len(hole)
        return edges

    edges = get_edges(glyph)
    for e0, e1 in edges:
        # Quad aus 2 Dreiecken
        all_faces.append([e0, e1, e1 + n])
        all_faces.append([e0, e1 + n, e0 + n])

    engrave_mesh = trimesh.Trimesh(
        vertices=all_verts,
        faces=np.array(all_faces),
        process=False
    )

    return engrave_mesh


def main():
    print("=" * 50)
    print("Tetraeder-Wuerfel Generator")
    print("=" * 50)

    print(f"\nKantenlaenge: {EDGE_LENGTH_MM} mm")
    print(f"Gravurtiefe: {ENGRAVE_DEPTH_MM} mm")
    print(f"Buchstabenhoehe: {LETTER_HEIGHT_MM} mm")
    print(f"Font: {FONT_PATH}")
    print(f"Buchstaben: {', '.join(LETTERS)}")

    # Font laden
    font = TTFont(FONT_PATH)
    print(f"\nFont geladen: Arial Bold")

    # Tetraeder erstellen
    tet = create_tetrahedron(EDGE_LENGTH_MM)
    print(f"Tetraeder: {len(tet.vertices)} Vertices, {len(tet.faces)} Flaechen")

    # Flaechen und ihre Vertices
    face_defs = [
        ([0, 2, 1], 'D'),  # Boden
        ([0, 1, 3], 'A'),  # Vorne
        ([1, 2, 3], 'C'),  # Rechts
        ([0, 3, 2], 'B'),  # Links
    ]

    # Gravuren erstellen und subtrahieren
    result = tet
    for face_indices, char in face_defs:
        verts = np.array([tet.vertices[i] for i in face_indices])
        print(f"  Graviere '{char}' ...", end="", flush=True)
        engrave = engrave_letter_on_face(result, verts, char, font)

        # Boolean difference
        try:
            result = trimesh.boolean.difference([result, engrave], engine='blender')
            print(f" OK")
        except Exception as e1:
            try:
                # Fallback: manuell via Mesh-Operationen
                result = trimesh.boolean.difference([result, engrave], engine='manifold')
                print(f" OK (manifold)")
            except Exception as e2:
                print(f" FEHLER: {e2}")
                # Versuche es ohne Boolean — Gravur separat
                print(f"    Warnung: Konnte '{char}' nicht gravieren")

    # Speichern
    result.export(OUTPUT_FILE)
    size = os.path.getsize(OUTPUT_FILE)
    print(f"\nGespeichert: {OUTPUT_FILE} ({size // 1024}KB)")
    print(f"\nFERTIG!")


if __name__ == '__main__':
    main()
