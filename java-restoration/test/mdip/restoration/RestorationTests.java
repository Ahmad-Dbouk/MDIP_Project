package mdip.restoration;

import java.awt.image.BufferedImage;

/** Numerical fixtures independent of YOLO and third-party test frameworks. */
public final class RestorationTests {
    private static int checks = 0;
    private static void check(boolean value, String message) {
        checks++;
        if (!value) throw new AssertionError(message);
    }
    private static BufferedImage constant(int width, int height, int rgb) {
        BufferedImage image = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < height; y++) for (int x = 0; x < width; x++) image.setRGB(x, y, rgb);
        return image;
    }
    private static int pixel(BufferedImage image, int x, int y) { return image.getRGB(x, y) & 0xffffff; }
    private static BufferedImage filter(BufferedImage image, String operation, int size) {
        return DefensiveRestorationService.apply(image, operation, size, 1.0);
    }
    public static void main(String[] args) {
        for (String operation : new String[]{"gaussian", "median", "opening", "closing"}) {
            BufferedImage input = constant(7, 5, 0x1955c9);
            BufferedImage output = filter(input, operation, 3);
            check(output.getWidth() == 7 && output.getHeight() == 5, operation + " dimensions");
            check(pixel(output, 0, 0) == 0x1955c9 && pixel(output, 6, 4) == 0x1955c9, operation + " constant and replicated borders");
            check(pixel(input, 0, 0) == 0x1955c9 && input != output, operation + " no mutation");
            check(pixel(filter(input, operation, 1), 2, 2) == 0x1955c9, operation + " identity kernel");
        }
        BufferedImage impulse = constant(7, 7, 0);
        impulse.setRGB(3, 3, 0xff0000);
        BufferedImage blur = filter(impulse, "gaussian", 3);
        check(pixel(blur, 3, 3) == 0x340000, "Gaussian 3x3 sigma=1 normalized impulse center is red 52");
        check(pixel(blur, 0, 0) == 0 && pixel(impulse, 3, 3) == 0xff0000, "Gaussian locality and input immutability");
        check(pixel(filter(impulse, "median", 3), 3, 3) == 0, "Median removes impulse");
        check(pixel(filter(impulse, "opening", 3), 3, 3) == 0, "Opening removes isolated speckle");
        BufferedImage hole = constant(7, 7, 0xffffff);
        hole.setRGB(3, 3, 0);
        check(pixel(filter(hole, "closing", 3), 3, 3) == 0xffffff, "Closing seals isolated contour hole");
        BufferedImage block = constant(9, 9, 0);
        for (int y = 3; y <= 5; y++) for (int x = 3; x <= 5; x++) block.setRGB(x, y, 0xffffff);
        BufferedImage opened = filter(block, "opening", 3);
        check(pixel(opened, 3, 3) == 0xffffff && pixel(opened, 5, 5) == 0xffffff && pixel(opened, 2, 2) == 0, "Opening preserves supported silhouette");
        BufferedImage ramp = constant(7, 7, 0);
        for (int y = 0; y < 7; y++) for (int x = 0; x < 7; x++) ramp.setRGB(x, y, (10 * x) * 0x010101);
        check(pixel(filter(ramp, "sobel", 3), 3, 3) == 0x505050, "Sobel derivative of linear ramp is 80");
        check(pixel(filter(ramp, "laplacian", 3), 3, 3) == 0, "Laplacian of linear ramp is zero");
        for (String operation : new String[]{"sobel", "laplacian"}) {
            check(pixel(filter(constant(5, 5, 0x1955c9), operation, 3), 0, 0) == 0, operation + " constant image has no edge");
            BufferedImage step = constant(7, 7, 0);
            for (int y = 0; y < 7; y++) for (int x = 3; x < 7; x++) step.setRGB(x, y, 0xffffff);
            BufferedImage edge = filter(step, operation, 3);
            check(pixel(edge, 2, 3) == 0xffffff && pixel(edge, 3, 3) == 0xffffff && pixel(edge, 0, 3) == 0, operation + " step edge and saturation");
        }
        BufferedImage resized = DefensiveRestorationService.resize(constant(9, 4, 0x1955c9), 3, 8);
        check(resized.getWidth() == 3 && resized.getHeight() == 8 && pixel(resized, 1, 1) == 0x1955c9, "Reference resize shape and color");
        for (int size : new int[]{0, 2, 17}) {
            try { filter(impulse, "median", size); throw new AssertionError("Invalid kernel accepted"); }
            catch (IllegalArgumentException expected) { checks++; }
        }
        for (double sigma : new double[]{0, -1, Double.NaN, Double.POSITIVE_INFINITY}) {
            try { DefensiveRestorationService.apply(impulse, "gaussian", 3, sigma); throw new AssertionError("Invalid sigma accepted"); }
            catch (IllegalArgumentException expected) { checks++; }
        }
        try { filter(impulse, "unknown", 3); throw new AssertionError("Unknown operation accepted"); }
        catch (IllegalArgumentException expected) { checks++; }
        System.out.println("Java restoration: " + checks + " checks passed.");
    }
}
