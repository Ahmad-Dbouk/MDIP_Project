package mdip.restoration;

import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.time.Instant;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.Locale;
import java.util.UUID;
import javax.imageio.ImageIO;

/** Standalone, dependency-free image processing. Never performs YOLO inference. */
public final class DefensiveRestorationService {
    private DefensiveRestorationService() {}

    public static BufferedImage apply(BufferedImage input, String operation, int size, double sigma) {
        if (input == null) throw new IllegalArgumentException("An image is required.");
        if (size < 1 || size > 15 || size % 2 == 0)
            throw new IllegalArgumentException("Kernel size must be odd, between 1 and 15.");
        if (!Double.isFinite(sigma) || sigma <= 0 || sigma > 10)
            throw new IllegalArgumentException("Sigma must be finite and in (0, 10].");
        return switch (operation) {
            case "gaussian" -> gaussian(input, size, sigma);
            case "median" -> neighborhood(input, size, "median");
            case "sobel" -> edges(input, true);
            case "laplacian" -> edges(input, false);
            case "opening" -> neighborhood(neighborhood(input, size, "min"), size, "max");
            case "closing" -> neighborhood(neighborhood(input, size, "max"), size, "min");
            default -> throw new IllegalArgumentException("Unknown operation: " + operation);
        };
    }

    private static int bound(int value, int length) { return Math.max(0, Math.min(length - 1, value)); }
    private static int channel(BufferedImage image, int x, int y, int shift) {
        return (image.getRGB(bound(x, image.getWidth()), bound(y, image.getHeight())) >> shift) & 255;
    }
    private static int clip(double value) { return Math.max(0, Math.min(255, (int) Math.round(value))); }

    private static BufferedImage gaussian(BufferedImage image, int size, double sigma) {
        int width = image.getWidth(), height = image.getHeight(), radius = size / 2;
        double[] kernel = new double[size];
        double total = 0;
        for (int i = 0; i < size; i++) {
            double offset = i - radius;
            kernel[i] = Math.exp(-offset * offset / (2 * sigma * sigma));
            total += kernel[i];
        }
        for (int i = 0; i < size; i++) kernel[i] /= total;
        // Preserve floating-point precision between separable convolution passes.
        double[][] horizontal = new double[3][Math.multiplyExact(width, height)];
        for (int c = 0; c < 3; c++)
            for (int y = 0; y < height; y++)
                for (int x = 0; x < width; x++)
                    for (int k = 0; k < size; k++)
                        horizontal[c][y * width + x] += kernel[k] * channel(image, x + k - radius, y, 16 - 8 * c);
        BufferedImage output = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < height; y++) for (int x = 0; x < width; x++) {
            int rgb = 0;
            for (int c = 0; c < 3; c++) {
                double value = 0;
                for (int k = 0; k < size; k++)
                    value += kernel[k] * horizontal[c][bound(y + k - radius, height) * width + x];
                rgb |= clip(value) << (16 - 8 * c);
            }
            output.setRGB(x, y, rgb);
        }
        return output;
    }

    private static BufferedImage neighborhood(BufferedImage image, int size, String mode) {
        BufferedImage output = new BufferedImage(image.getWidth(), image.getHeight(), BufferedImage.TYPE_INT_RGB);
        int radius = size / 2;
        int[] values = new int[size * size];
        for (int y = 0; y < image.getHeight(); y++) for (int x = 0; x < image.getWidth(); x++) {
            int rgb = 0;
            for (int shift : new int[]{16, 8, 0}) {
                int n = 0;
                for (int dy = -radius; dy <= radius; dy++)
                    for (int dx = -radius; dx <= radius; dx++) values[n++] = channel(image, x + dx, y + dy, shift);
                Arrays.sort(values);
                int value = switch (mode) {
                    case "min" -> values[0];
                    case "max" -> values[values.length - 1];
                    default -> values[values.length / 2];
                };
                rgb |= value << shift;
            }
            output.setRGB(x, y, rgb);
        }
        return output;
    }

    private static double gray(BufferedImage image, int x, int y) {
        return .299 * channel(image, x, y, 16) + .587 * channel(image, x, y, 8) + .114 * channel(image, x, y, 0);
    }
    private static BufferedImage edges(BufferedImage image, boolean sobel) {
        int[][] gx = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
        int[][] gy = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};
        int[][] lap = {{0, 1, 0}, {1, -4, 1}, {0, 1, 0}};
        BufferedImage output = new BufferedImage(image.getWidth(), image.getHeight(), BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < image.getHeight(); y++) for (int x = 0; x < image.getWidth(); x++) {
            double first = 0, second = 0;
            for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
                double pixel = gray(image, x + dx, y + dy);
                first += pixel * (sobel ? gx[dy + 1][dx + 1] : lap[dy + 1][dx + 1]);
                if (sobel) second += pixel * gy[dy + 1][dx + 1];
            }
            int value = clip(sobel ? Math.hypot(first, second) : Math.abs(first));
            output.setRGB(x, y, value * 0x010101);
        }
        return output;
    }

    /** Explicit reference alignment for metrics only; never used by original detection. */
    public static BufferedImage resize(BufferedImage image, int width, int height) {
        if (width < 1 || height < 1 || width > 12000 || height > 12000)
            throw new IllegalArgumentException("Invalid reference dimensions.");
        BufferedImage output = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        Graphics2D graphics = output.createGraphics();
        try {
            graphics.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
            graphics.drawImage(image, 0, 0, width, height, null);
        } finally { graphics.dispose(); }
        return output;
    }

    private static String sha256(Path path) throws Exception {
        return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(Files.readAllBytes(path)));
    }

    // CLI: input.png output.png log.json operation[:size[:sigma]],... [or resize:width:height]
    public static void main(String[] args) {
        try {
            if (args.length != 4) throw new IllegalArgumentException("Expected input, output, log and pipeline arguments.");
            Path source = Path.of(args[0]), destination = Path.of(args[1]), logPath = Path.of(args[2]);
            if (source.toAbsolutePath().normalize().equals(destination.toAbsolutePath().normalize()))
                throw new IllegalArgumentException("Input and output must be separate files.");
            if (destination.toAbsolutePath().normalize().equals(logPath.toAbsolutePath().normalize()))
                throw new IllegalArgumentException("Output and log must be separate files.");
            if (Files.exists(destination) || Files.exists(logPath))
                throw new IllegalArgumentException("Output and log must be new files.");
            BufferedImage image = ImageIO.read(source.toFile());
            if (image == null) throw new IllegalArgumentException("Unsupported or invalid image.");
            int inputWidth = image.getWidth(), inputHeight = image.getHeight();
            long start = System.nanoTime();
            StringBuilder operations = new StringBuilder();
            String[] specs = args[3].split(",", -1);
            if (specs.length < 1 || specs.length > 12) throw new IllegalArgumentException("Use 1 to 12 operations.");
            for (String spec : specs) {
                String[] parts = spec.split(":", -1);
                if (parts.length != 3) throw new IllegalArgumentException("Each operation needs exactly two parameters.");
                String name = parts[0];
                if (!operations.isEmpty()) operations.append(',');
                if (name.equals("resize")) {
                    if (specs.length != 1) throw new IllegalArgumentException("Reference resize must run independently.");
                    int width = Integer.parseInt(parts[1]), height = Integer.parseInt(parts[2]);
                    image = resize(image, width, height);
                    operations.append(String.format(Locale.ROOT,
                        "{\"operation\":\"resize\",\"parameters\":{\"width\":%d,\"height\":%d,\"interpolation\":\"bilinear\"}}", width, height));
                } else {
                    int size = Integer.parseInt(parts[1]);
                    double sigma = Double.parseDouble(parts[2]);
                    image = apply(image, name, size, sigma);
                    String parameters = switch (name) {
                        case "gaussian" -> String.format(Locale.ROOT, "{\"kernel_size\":%d,\"sigma\":%s}", size, sigma);
                        case "sobel" -> "{\"kernel_size\":3,\"grayscale\":\"BT.601\",\"response\":\"gradient_magnitude_clipped_0_255\"}";
                        case "laplacian" -> "{\"kernel_size\":3,\"grayscale\":\"BT.601\",\"response\":\"absolute_clipped_0_255\"}";
                        default -> String.format(Locale.ROOT, "{\"kernel_size\":%d,\"channels\":\"RGB_independent\",\"shape\":\"square\"}", size);
                    };
                    operations.append("{\"operation\":\"").append(name).append("\",\"parameters\":").append(parameters).append('}');
                }
            }
            if (!ImageIO.write(image, "png", destination.toFile())) throw new IllegalStateException("PNG encoder unavailable.");
            String log = String.format(Locale.ROOT,
                "{\"schema_version\":1,\"run_id\":\"%s\",\"created_at\":\"%s\",\"engine\":\"mdip-java-restoration-v1\","
                + "\"input_sha256\":\"%s\",\"output_sha256\":\"%s\",\"input_width\":%d,\"input_height\":%d,"
                + "\"output_width\":%d,\"output_height\":%d,\"border\":\"replicate\",\"operations\":[%s],\"duration_ms\":%.3f}",
                UUID.randomUUID(), Instant.now(), sha256(source), sha256(destination), inputWidth, inputHeight,
                image.getWidth(), image.getHeight(), operations, (System.nanoTime() - start) / 1e6);
            Files.writeString(logPath, log);
        } catch (Exception exception) {
            System.err.println("Restoration failed: " + exception.getMessage());
            System.exit(1);
        }
    }
}
