import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import random
import os


class LetterDataGenerator:
    def __init__(self, image_width=64, image_height=64,
                 rotation_range=(0, 360),
                 scale_x_range=(0.5, 1.5),
                 scale_y_range=(0.5, 1.5),
                 warp_strength=0.7):
        """
        Initialize the letter generator

        Args:
            image_width: Width of output images
            image_height: Height of output images
            rotation_range: Tuple (min, max) degrees for rotation
            scale_x_range: Tuple (min, max) for horizontal scaling (Dehnen)
            scale_y_range: Tuple (min, max) for vertical scaling (Stauchen)
            warp_strength: Strength of perspective warping (0.0-1.0)
        """
        self.width = image_width
        self.height = image_height
        self.letters = ['H', 'S', 'U']
        self.rotation_range = rotation_range
        self.scale_x_range = scale_x_range
        self.scale_y_range = scale_y_range
        self.warp_strength = warp_strength

    def generate_letter_image(self, letter, font_size=None):
        if font_size is None:
            font_size = int(min(self.width, self.height) * 0.7)

        # Create a larger canvas for transformations
        canvas_size = max(self.width, self.height) * 3
        img = Image.new('L', (canvas_size, canvas_size), color=0)
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except:
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size)
            except:
                font = ImageFont.load_default()

        bbox = draw.textbbox((0, 0), letter, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        x = (canvas_size - text_width) // 2 - bbox[0]
        y = (canvas_size - text_height) // 2 - bbox[1]

        draw.text((x, y), letter, fill=255, font=font)

        return np.array(img)

    def apply_rotation(self, img, angle=None):
        if angle is None:
            angle = random.uniform(self.rotation_range[0], self.rotation_range[1])

        h, w = img.shape
        center = (w // 2, h // 2)

        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(img, M, (w, h),
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=0)
        return rotated

    def apply_perspective_warp(self, img):
        """Apply random perspective transformation (warping)"""
        h, w = img.shape

        # Define random displacement for corners based on warp_strength
        max_displacement = min(h, w) * self.warp_strength

        src_points = np.float32([
            [0, 0],
            [w - 1, 0],
            [w - 1, h - 1],
            [0, h - 1]
        ])

        dst_points = np.float32([
            [random.uniform(-max_displacement, max_displacement),
             random.uniform(-max_displacement, max_displacement)],
            [w - 1 + random.uniform(-max_displacement, max_displacement),
             random.uniform(-max_displacement, max_displacement)],
            [w - 1 + random.uniform(-max_displacement, max_displacement),
             h - 1 + random.uniform(-max_displacement, max_displacement)],
            [random.uniform(-max_displacement, max_displacement),
             h - 1 + random.uniform(-max_displacement, max_displacement)]
        ])

        M = cv2.getPerspectiveTransform(src_points, dst_points)
        warped = cv2.warpPerspective(img, M, (w, h),
                                     borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=0)
        return warped

    def apply_scaling(self, img, scale_x=None, scale_y=None):
        """Apply random scaling (Stauchen und Dehnen)"""
        if scale_x is None:
            scale_x = random.uniform(self.scale_x_range[0], self.scale_x_range[1])
        if scale_y is None:
            scale_y = random.uniform(self.scale_y_range[0], self.scale_y_range[1])

        h, w = img.shape

        # Apply scaling
        scaled = cv2.resize(img, None, fx=scale_x, fy=scale_y,
                            interpolation=cv2.INTER_LINEAR)

        return scaled

    def fit_to_canvas(self, img):
        """Fit the transformed letter to the target canvas size"""
        # Find the bounding box of the letter
        coords = cv2.findNonZero(img)
        if coords is None:
            # Return empty image if no letter found
            return np.zeros((self.height, self.width), dtype=np.uint8)

        x, y, w, h = cv2.boundingRect(coords)

        # Crop to bounding box with some padding
        padding = 10
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(img.shape[1], x + w + padding)
        y2 = min(img.shape[0], y + h + padding)

        cropped = img[y1:y2, x1:x2]

        # Calculate scaling to fit in target size
        h_crop, w_crop = cropped.shape
        scale = min(self.width / w_crop, self.height / h_crop) * 0.9

        new_w = int(w_crop * scale)
        new_h = int(h_crop * scale)

        resized = cv2.resize(cropped, (new_w, new_h),
                             interpolation=cv2.INTER_LINEAR)

        # Center on canvas
        canvas = np.zeros((self.height, self.width), dtype=np.uint8)
        x_offset = (self.width - new_w) // 2
        y_offset = (self.height - new_h) // 2

        canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

        return canvas

    def generate_sample(self, letter=None, rotation=True, warp=True,
                        scale=True, threshold=True):
        """
        Generate a single training sample

        Args:
            letter: Specific letter or None for random
            rotation: Apply rotation transformation
            warp: Apply perspective warping
            scale: Apply scaling transformation
            threshold: Apply binary threshold

        Returns:
            image: Binary image (height x width)
            label: Letter label (0=H, 1=S, 2=U)
        """
        if letter is None:
            letter = random.choice(self.letters)

        label = self.letters.index(letter)

        # Generate base letter
        img = self.generate_letter_image(letter)

        # Apply transformations
        if scale:
            img = self.apply_scaling(img)

        if rotation:
            img = self.apply_rotation(img)

        if warp and random.random() > 0.3:  # Apply warp 70% of the time
            img = self.apply_perspective_warp(img)

        # Fit to target canvas
        img = self.fit_to_canvas(img)

        # Apply binary threshold
        if threshold:
            _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

        return img, label

    def generate_dataset(self, num_samples_per_letter=1000, output_dir='dataset'):
        """
        Generate a complete dataset

        Args:
            num_samples_per_letter: Number of samples per letter
            output_dir: Directory to save images
        """
        os.makedirs(output_dir, exist_ok=True)

        images = []
        labels = []

        for letter in self.letters:
            letter_dir = os.path.join(output_dir, letter)
            os.makedirs(letter_dir, exist_ok=True)

            for i in range(num_samples_per_letter):
                img, label = self.generate_sample(letter)
                images.append(img)
                labels.append(label)

                # Save image
                filename = os.path.join(letter_dir, f"{letter}_{i:04d}.png")
                cv2.imwrite(filename, img)

                if (i + 1) % 100 == 0:
                    print(f"Generated {i + 1}/{num_samples_per_letter} samples for '{letter}'")

        print(f"\nDataset generation complete!")
        print(f"Total images: {len(images)}")
        print(f"Saved to: {output_dir}")

        return np.array(images), np.array(labels)


# Example usage
if __name__ == "__main__":
    # Initialize generator with custom parameters
    generator = LetterDataGenerator(
        image_width=128,
        image_height=128,
        rotation_range=(0, 360),  # Full rotation
        scale_x_range=(0.6, 1.4),  # Horizontal Dehnen
        scale_y_range=(0.6, 1.4),  # Vertical Stauchen
        warp_strength=0.3  # Warping intensity
    )

    # Generate single samples for visualization
    print("Generating sample images...")
    for i in range(5):
        img, label = generator.generate_sample()
        letter = generator.letters[label]
        cv2.imwrite(f"sample_{letter}_{i}.png", img)
        print(f"Generated sample_{letter}_{i}.png")

    images, labels = generator.generate_dataset(
       num_samples_per_letter=1000,
       output_dir='training_data'
    )

    print("\nTo generate a full dataset, uncomment the last lines in the script.")
    print("You can also use the generator in your own code:")
    print("  generator = LetterDataGenerator(image_width=64, image_height=64)")
    print("  img, label = generator.generate_sample()")