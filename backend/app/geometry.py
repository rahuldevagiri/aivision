"""From a segmentation mask to a polygon: our own code, no image library needed.

  mask_to_polygon(mask, all_pieces=False)
    1. keep the largest connected region and fill its holes (a click means one object);
       with all_pieces, keep every sizeable region (a box around a person cut in two by a
       table must give the whole person, not the bigger half)
    2. trace each region's outer boundary pixel by pixel (Moore-neighbour tracing)
    3. simplify the boundary (Douglas-Peucker): drop points that lie within `epsilon`
       pixels of the line between their neighbours, so a smooth outline needs few points
    4. several regions: join them into one outline with zero-width "bridges" (the keyhole
       trick), so every tool that reads one polygon per object still works
"""
import numpy as np
from scipy import ndimage

# The 8 neighbours of a pixel, clockwise, starting with the one to the west: (dy, dx).
NEIGHBOURS = [(0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1)]


MIN_PIECE_SHARE = 0.05   # with all_pieces: drop regions smaller than 5 % of the largest (specks)
MIN_PIECE_PIXELS = 9


def regions(mask: np.ndarray, all_pieces: bool = False, at=()) -> list[np.ndarray]:
    """The mask's regions to outline, largest first, holes filled. One unless all_pieces.
    `at`: clicked points (x, y). Without all_pieces, the pieces under the clicks are kept
    rather than the largest piece (the user clicked that one); the largest if no click hits."""
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    if count == 0:
        return []
    sizes = ndimage.sum(mask, labels, index=range(1, count + 1))
    order = np.argsort(-sizes)
    if not all_pieces:
        h, w = mask.shape
        clicked = {int(labels[int(y), int(x)]) - 1 for x, y in at if 0 <= x < w and 0 <= y < h}
        clicked.discard(-1)                       # a click on background hits no piece
        if clicked:
            return [ndimage.binary_fill_holes(labels == i + 1) for i in order if i in clicked]
        order = order[:1]
    keep = [i for i in order if i == order[0]
            or (sizes[i] >= MIN_PIECE_SHARE * sizes[order[0]] and sizes[i] >= MIN_PIECE_PIXELS)]
    return [ndimage.binary_fill_holes(labels == i + 1) for i in keep]


def largest_region(mask: np.ndarray) -> np.ndarray:
    """The biggest 8-connected region of the mask, with its holes filled."""
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    if count == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = ndimage.sum(mask, labels, index=range(1, count + 1))
    return ndimage.binary_fill_holes(labels == (int(np.argmax(sizes)) + 1))


def trace_boundary(mask: np.ndarray) -> list[tuple[int, int]]:
    """Outer boundary of one region as (x, y) pixel positions, clockwise.

    Moore-neighbour tracing: stand on a boundary pixel, look around it clockwise starting
    next to the last background pixel seen, step to the first object pixel found, repeat.
    Stops when the start pixel is entered again from the same side (Jacob's criterion),
    which also handles regions only one pixel wide.
    """
    padded = np.pad(mask.astype(bool), 1)
    ys, xs = np.nonzero(padded)
    if len(ys) == 0:
        return []
    start = (int(ys[0]), int(xs[0]))           # topmost, then leftmost: its west neighbour is background
    boundary, current, back = [start], start, 0  # back: index of the background neighbour we look from
    first_move = None
    for _ in range(4 * padded.size):
        for k in range(1, 9):
            d = (back + k) % 8
            ny, nx = current[0] + NEIGHBOURS[d][0], current[1] + NEIGHBOURS[d][1]
            if padded[ny, nx]:
                previous = (current[0] + NEIGHBOURS[(d - 1) % 8][0], current[1] + NEIGHBOURS[(d - 1) % 8][1])
                back = NEIGHBOURS.index((previous[0] - ny, previous[1] - nx))
                current = (ny, nx)
                break
        else:
            break                                  # a single isolated pixel
        if first_move is None:
            first_move = (current, back)
        elif (current, back) == first_move:
            break
        boundary.append(current)
    if len(boundary) > 1 and boundary[-1] == boundary[0]:
        boundary.pop()
    return [(x - 1, y - 1) for y, x in boundary]   # undo the padding


def simplify(points: np.ndarray, epsilon: float) -> np.ndarray:
    """Douglas-Peucker on an open chain of points (n, 2)."""
    if len(points) < 3:
        return points
    start, end = points[0], points[-1]
    line = end - start
    length = np.hypot(*line)
    if length == 0:
        distances = np.hypot(*(points - start).T)
    else:   # distance of every point to the line start-end
        distances = np.abs(line[0] * (points[:, 1] - start[1]) - line[1] * (points[:, 0] - start[0])) / length
    i = int(np.argmax(distances))
    if distances[i] <= epsilon:
        return np.array([start, end])
    return np.vstack([simplify(points[: i + 1], epsilon)[:-1], simplify(points[i:], epsilon)])


def box_of(region: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(region)
    return [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]


def ring(region: np.ndarray, epsilon: float) -> np.ndarray:
    """Simplified closed outline (n, 2) of one region, as (x, y) on pixel centres."""
    boundary = np.array(trace_boundary(region), dtype=float) + 0.5
    if len(boundary) < 3:   # a tiny region: use its box as the outline
        x, y, w, h = box_of(region)
        return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
    # A closed outline: split it at the point farthest from the start and simplify both halves.
    far = int(np.argmax(np.hypot(*(boundary - boundary[0]).T)))
    first = simplify(boundary[: far + 1], epsilon)
    second = simplify(np.vstack([boundary[far:], boundary[:1]]), epsilon)
    return np.vstack([first[:-1], second[:-1]])


def join_rings(rings: list[np.ndarray]) -> np.ndarray:
    """One outline through several: each next ring is attached at its closest point by a bridge
    that goes there and back on the same line, so it adds no area (the "keyhole" trick)."""
    joined = rings[0]
    for r in rings[1:]:
        distances = np.hypot(joined[:, None, 0] - r[None, :, 0], joined[:, None, 1] - r[None, :, 1])
        i, j = np.unravel_index(int(np.argmin(distances)), distances.shape)
        loop = np.vstack([r[j:], r[:j], r[j:j + 1]])          # around r, back to where it started
        joined = np.vstack([joined[: i + 1], loop, joined[i:]])  # ...then back to joined[i]
    return joined


def mask_to_polygon(mask: np.ndarray, epsilon: float = 1.5, all_pieces: bool = False,
                    at=()) -> tuple[list[list[float]], list[float]] | None:
    """(polygon as [[x, y], ...] in pixel units, box [x, y, w, h]) of the mask's main region
    (the clicked pieces when `at` gives clicks), or of all its sizeable regions with all_pieces;
    None if the mask is empty. Points sit on pixel centres (x + 0.5, y + 0.5)."""
    parts = regions(mask, all_pieces, at)
    if not parts:
        return None
    box = box_of(np.logical_or.reduce(parts))
    polygon = join_rings([ring(region, epsilon) for region in parts])
    return [[round(float(x), 1), round(float(y), 1)] for x, y in polygon], box
