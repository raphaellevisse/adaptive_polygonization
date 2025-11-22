import cv2
import numpy as np
import torch
from skimage import filters
import time
import logging
import traceback


def process_class(cls_idx, max_conf, class_map, arg_threshold, offset, downsampled_polygonization, hole_tresh, island_tresh, epsilon):
    try:
        t0 = time.time()
        double_coordinates = downsampled_polygonization
        mask = (class_map == cls_idx)
        conf_mask = max_conf * mask
        refined_mask = filters.apply_hysteresis_threshold(conf_mask, low = 0.25, high = 0.45)
        polygon_list = postprocess_mask(refined_mask, hole_tresh=hole_tresh, island_tresh=island_tresh, double_coordinates=double_coordinates, offset=offset, epsilon=epsilon)
        duration = time.time() - t0
        return cls_idx, polygon_list, duration
    except Exception as e:
        logging.debug(f"Error in process_class: {e}\n{traceback.format_exc()}")
        return cls_idx, [], 0
    
def postprocess_mask(binary_mask, hole_tresh=100*100, island_tresh=70*70, double_coordinates=False, offset=[0, 0], epsilon=10.0)-> tuple[list[list[int]], list[list[int]]]:
    """Postprocessing for one class"""
    #logging.debug(f"Hole threshold: {hole_tresh} | Island threshold: {island_tresh} | Epsilon: {epsilon}")
    binary_mask = cleanup_binary_mask(binary_mask, hole_tresh=hole_tresh, island_tresh=island_tresh)
    polygon_list = naive_polygon_extraction_prediction(binary_mask, double_coordinates=double_coordinates, offset=offset, epsilon=epsilon)
    return polygon_list
    
def cleanup_binary_mask(binary_mask, hole_tresh=100*100, island_tresh=70*70)-> np.ndarray:
    for _ in range(1000):
        binary_mask, changed = remove_small_regions(binary_mask, area_thresh=hole_tresh, mode='holes')
        if not changed:
            break
    for _ in range(1000):
        binary_mask, changed = remove_small_regions(binary_mask, area_thresh=island_tresh, mode='islands')
        if not changed:
            break
    return binary_mask
def mask_outside_polygon(max_conf: torch.Tensor, bounding_polygon: list, H: int, W: int) -> torch.Tensor:
    polygon_mask = np.zeros((H, W), dtype=np.uint8)
    polygon = np.array(bounding_polygon, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(polygon_mask, [polygon], 1)

    polygon_mask_tensor = torch.from_numpy(polygon_mask).to(max_conf.device).bool()
    max_conf = max_conf.masked_fill(~polygon_mask_tensor, 0)
    return max_conf

def double_polygon_coordinates_fast(polygon_list):
    arr = np.array(polygon_list)
    arr *= 2
    return arr.tolist()

def remove_small_regions(
        mask: np.ndarray, area_thresh: float, mode: str
) -> tuple[np.ndarray, bool]:
    """
    Removes small disconnected regions and holes in a mask. Returns the
    mask and an indicator of if the mask has been modified.
    """
    assert mode in ["holes", "islands"]
    correct_holes = mode == "holes"
    working_mask = (correct_holes ^ mask).astype(np.uint8)
    n_labels, regions, stats, _ = cv2.connectedComponentsWithStats(working_mask, 8)
    sizes = stats[:, -1][1:]  # Row 0 is background label
    small_regions = [i + 1 for i, s in enumerate(sizes) if s < area_thresh]
    if len(small_regions) <= 1:
        return mask, False
    fill_labels = [0] + small_regions
    if not correct_holes:
        fill_labels = [i for i in range(n_labels) if i not in fill_labels]
        # If every region is below threshold, keep largest
        if len(fill_labels) == 0:
            fill_labels = [int(np.argmax(sizes)) + 1]
    mask = np.isin(regions, fill_labels)
    return mask, True

def morph_smooth(mask, kernel_size):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask



def naive_polygon_extraction_prediction(mask, double_coordinates:bool=False, offset=[0, 0], epsilon=10.0):
    result = []
    scale = 2 if double_coordinates else 1
    if np.any(mask):
        contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        hierarchy = hierarchy[0] if hierarchy is not None else []
        contour_info = []

        for idx, contour in enumerate(contours):
            if len(contour) < 3:
                continue
            approx = cv2.approxPolyDP(contour, epsilon, closed=True)
            if len(approx) < 3:
                continue
            polygon = approx.squeeze().tolist()
            if not isinstance(polygon[0], list):
                polygon = [polygon]
            parent_idx = hierarchy[idx][3]
            polygon = [[int(coord[0] * scale + offset[0]), int(coord[1] * scale + offset[1])] for coord in polygon]
            contour_info.append({
                "idx": idx,
                "polygon": polygon,
                "parent": parent_idx
            })

        exterior_map = {}
        for item in contour_info:
            if item["parent"] == -1:
                exterior_map[item["idx"]] = {
                    "exterior": item["polygon"],
                    "interior": []
                }

        for item in contour_info:
            parent = item["parent"]
            if parent in exterior_map:
                exterior_map[parent]["interior"].append(item["polygon"])

        result = list(exterior_map.values())

    return result

def overlay_polygons_on_image(image: np.ndarray, polygons_by_class: dict, conf_map: np.ndarray, color_palette: list, alpha: float = 0.5) -> np.ndarray:
    overlay = image.copy()
    for cls_idx, instances in polygons_by_class.items():
        cls_idx = int(cls_idx)
        color = tuple(int(c) for c in color_palette[cls_idx])
        for instance in instances:
            exterior = instance.get("exterior", [])
            if exterior:
                pts = np.array(exterior, dtype=np.int32).reshape((-1, 1, 2))
                cv2.fillPoly(overlay, [pts], color=color)
                for x, y in exterior:
                    cv2.putText(overlay, f"{(conf_map[int(y), int(x)]/255):.3f}", (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    cv2.circle(overlay, (int(x), int(y)), radius=8, color=(0, 0, 255), thickness=-1)
            for hole in instance.get("interior", []):
                pts = np.array(hole, dtype=np.int32).reshape((-1, 1, 2))
                cv2.fillPoly(overlay, [pts], color=(0, 0, 0))
                for x, y in hole:
                    cv2.putText(overlay, f"{(conf_map[int(y), int(x)]/255):.3f}", (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    cv2.circle(overlay, (int(x), int(y)), radius=8, color=(0, 0, 255), thickness=-1)
    blended = ((1 - alpha) * image + alpha * overlay).astype(np.uint8)
    return blended

if __name__ == "__main__":
    mask = cv2.imread("test_files/half_conf_map_1.png", cv2.IMREAD_GRAYSCALE)
    mask = mask.astype(np.float32) / 255.0
    # Gaussian blur the mask
    #mask = filters.gaussian(mask, sigma=5.0)
    binary_mask = filters.apply_hysteresis_threshold(mask, low = 0.25, high = 0.45)
    #result = postprocess_mask(binary_mask, hole_tresh=100*100//4, island_tresh=70*70//4, double_coordinates=True, offset=[0, 0], epsilon=6.0//2)
    binary_mask = cleanup_binary_mask(binary_mask, hole_tresh=100*100//4, island_tresh=70*70//4)
    result = polygonize_with_confidence(binary_mask, mask, eps_min=0.5, eps_max=12.0, double_coordinates=True)

    #result = naive_polygon_extraction_prediction(mask, epsilon = 3, double_coordinates=True)
    
    polygons_by_class = {0: result}
    
    # save the result as an image, show the points
    image = cv2.imread("test_files/04LandscapeipbPropertiesTower1ConstructionDocuments-pdf-35-abffa268-5bf4-4dfb-ae7a-0452ea3f412b.png")
    upsampled_mask = cv2.resize(mask.astype(np.uint8), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    color = np.zeros_like(image)
    color[:, :, 2] = 255   # red in BGR
    upsampled_mask = upsampled_mask.astype(bool)

    # blend only on masked area
    image[upsampled_mask] = (image[upsampled_mask] * 0.3 + color[upsampled_mask] * 0.7).astype(np.uint8)
    upsampled_conf_map = cv2.resize((mask*255).astype(np.uint8), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_AREA)


    print("Finished upsampling mask")
    blended = overlay_polygons_on_image(image, polygons_by_class, upsampled_conf_map, color_palette=[[0, 0, 0]], alpha=0.5)
    cv2.imwrite("test_files/result_marching_squares.png", blended)








