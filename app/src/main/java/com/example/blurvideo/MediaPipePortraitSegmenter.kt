package com.example.blurvideo

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.SystemClock
import android.util.Log
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.ByteBufferExtractor
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.imagesegmenter.ImageSegmenter
import com.google.mediapipe.tasks.vision.imagesegmenter.ImageSegmenterResult
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteOrder
import java.security.MessageDigest
import java.util.concurrent.Executor
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/**
 * Optional higher-detail person matte based on MediaPipe's six-class selfie model.
 *
 * The model separates background, hair, body skin, face skin, clothes and
 * accessories. Its six confidence maps are collapsed into one foreground
 * confidence mask, so the GL compositor can preserve the complete person.
 *
 * A verified model is downloaded once into app-private storage. Until it is
 * ready, the caller should continue using ML Kit's bundled selfie segmenter.
 */
class MediaPipePortraitSegmenter(
    context: Context,
    private val inferenceExecutor: Executor,
    private val onStatus: (String) -> Unit,
    private val onFailure: (String) -> Unit
) {
    private val appContext = context.applicationContext
    private val downloadExecutor = Executors.newSingleThreadExecutor()
    private val closed = AtomicBoolean(false)
    private val model = AtomicReference<ImageSegmenter?>(null)
    private val pendingFrame = AtomicReference<PendingFrame?>(null)
    private val lastTimestamp = AtomicLong(0L)

    private data class PendingFrame(
        val sourceBitmap: Bitmap,
        val modelBitmap: Bitmap,
        val modelImage: MPImage,
        val maskCallback: (ByteArray, Int, Int) -> Unit,
        val completion: () -> Unit
    )

    init {
        onStatus("Downloading detailed person model…")
        downloadExecutor.execute {
            val modelFile = try {
                ensureModelFile()
            } catch (error: Exception) {
                Log.w(TAG, "Advanced segmentation model download failed", error)
                onStatus("Using standard person segmentation · model download failed")
                null
            }

            if (modelFile != null && !closed.get()) {
                inferenceExecutor.execute {
                    if (closed.get()) return@execute
                    initializeSegmenter(modelFile)
                }
            }
        }
    }

    fun isReady(): Boolean = model.get() != null && !closed.get()

    /**
     * Enqueues one frame for MediaPipe. The input must be ARGB_8888.
     * Returns false if the model is not ready or the frame could not be queued;
     * the caller can then process that frame with its existing ML Kit fallback.
     */
    fun submit(
        sourceBitmap: Bitmap,
        rotationDegrees: Int,
        onMask: (ByteArray, Int, Int) -> Unit,
        onComplete: () -> Unit
    ): Boolean {
        if (closed.get()) return false
        val activeModel = model.get() ?: return false

        val modelBitmap = try {
            makeUprightCopy(sourceBitmap, rotationDegrees)
        } catch (error: Exception) {
            Log.w(TAG, "Could not rotate frame for MediaPipe", error)
            return false
        }

        val modelImage = try {
            BitmapImageBuilder(modelBitmap).build()
        } catch (error: Exception) {
            if (!modelBitmap.isRecycled) modelBitmap.recycle()
            Log.w(TAG, "Could not prepare MediaPipe input image", error)
            return false
        }
        val frame = PendingFrame(sourceBitmap, modelBitmap, modelImage, onMask, onComplete)
        if (!pendingFrame.compareAndSet(null, frame)) {
            runCatching { modelImage.close() }
            if (!modelBitmap.isRecycled) modelBitmap.recycle()
            return false
        }

        val timestamp = lastTimestamp.updateAndGet { previous ->
            maxOf(SystemClock.uptimeMillis(), previous + 1L)
        }

        return try {
            activeModel.segmentAsync(modelImage, timestamp)
            true
        } catch (error: Exception) {
            Log.w(TAG, "MediaPipe rejected frame; ML Kit fallback will be used", error)
            if (pendingFrame.compareAndSet(frame, null)) {
                releaseFrame(frame, invokeCompletion = false)
            }
            model.compareAndSet(activeModel, null)
            runCatching { activeModel.close() }
            onFailure("Advanced segmentation stopped · using standard person segmentation")
            false
        }
    }

    private fun initializeSegmenter(modelFile: File) {
        if (closed.get()) return

        fun create(delegate: Delegate): ImageSegmenter {
            val baseOptions = BaseOptions.builder()
                .setModelAssetPath(modelFile.absolutePath)
                .setDelegate(delegate)
                .build()

            val options = ImageSegmenter.ImageSegmenterOptions.builder()
                .setBaseOptions(baseOptions)
                .setRunningMode(RunningMode.LIVE_STREAM)
                .setOutputCategoryMask(false)
                .setOutputConfidenceMasks(true)
                .setResultListener { result, inputImage ->
                    handleResult(result, inputImage)
                }
                .setErrorListener { error ->
                    handleError(error)
                }
                .build()

            return ImageSegmenter.createFromOptions(appContext, options)
        }

        try {
            val gpuModel = create(Delegate.GPU)
            if (closed.get()) {
                gpuModel.close()
                return
            }
            model.set(gpuModel)
            onStatus("Advanced segmentation active · GPU")
            Log.i(TAG, "MediaPipe multiclass segmentation initialized on GPU")
        } catch (gpuError: Exception) {
            Log.w(TAG, "MediaPipe GPU delegate unavailable; trying CPU", gpuError)
            try {
                val cpuModel = create(Delegate.CPU)
                if (closed.get()) {
                    cpuModel.close()
                    return
                }
                model.set(cpuModel)
                onStatus("Advanced segmentation active · CPU")
                Log.i(TAG, "MediaPipe multiclass segmentation initialized on CPU")
            } catch (cpuError: Exception) {
                Log.e(TAG, "MediaPipe initialization failed; keeping ML Kit fallback", cpuError)
                onStatus("Using standard person segmentation · advanced model unsupported")
                onFailure("Advanced model could not start; standard segmentation remains active")
            }
        }
    }

    private fun handleResult(result: ImageSegmenterResult, inputImage: MPImage) {
        val frame = pendingFrame.getAndSet(null)
        val masks = result.confidenceMasks().orElse(null)
        if (frame == null) {
            masks?.forEach { mask -> runCatching { mask.close() } }
            runCatching { inputImage.close() }
            return
        }

        try {
            if (masks.isNullOrEmpty()) {
                onFailure("Advanced model returned no confidence masks")
            } else {
                // In the multiclass selfie model, channel zero is background.
                // The complement retains hair, skin, clothing and accessories.
                val backgroundMask = masks[0]
                val width = backgroundMask.width
                val height = backgroundMask.height
                val values = ByteBufferExtractor.extract(backgroundMask)
                    .duplicate()
                    .order(ByteOrder.nativeOrder())
                    .asFloatBuffer()

                val pixelCount = width * height
                if (values.remaining() >= pixelCount) {
                    val modelMask = ByteArray(pixelCount)
                    for (index in 0 until pixelCount) {
                        val backgroundConfidence = values.get(index).coerceIn(0f, 1f)
                        modelMask[index] = (
                            (1f - backgroundConfidence) * 255f + 0.5f
                        ).toInt().coerceIn(0, 255).toByte()
                    }
                    val inputWidth = frame.modelBitmap.width
                    val inputHeight = frame.modelBitmap.height
                    val foreground = resizeMask(
                        modelMask, width, height, inputWidth, inputHeight
                    )
                    frame.maskCallback(foreground, inputWidth, inputHeight)
                } else {
                    onFailure("Advanced model returned an incomplete mask")
                }
            }
        } catch (error: Exception) {
            Log.w(TAG, "Could not extract MediaPipe confidence mask", error)
            onFailure("Advanced mask processing failed; standard segmentation remains available")
        } finally {
            masks?.forEach { mask ->
                runCatching { mask.close() }
            }
            if (inputImage !== frame.modelImage) runCatching { inputImage.close() }
            releaseFrame(frame, invokeCompletion = true)
        }
    }

    private fun resizeMask(
        source: ByteArray,
        sourceWidth: Int,
        sourceHeight: Int,
        targetWidth: Int,
        targetHeight: Int
    ): ByteArray {
        if (sourceWidth == targetWidth && sourceHeight == targetHeight) return source
        val output = ByteArray(targetWidth * targetHeight)
        val scaleX = sourceWidth.toFloat() / targetWidth
        val scaleY = sourceHeight.toFloat() / targetHeight
        for (y in 0 until targetHeight) {
            val sy = ((y + 0.5f) * scaleY - 0.5f)
                .coerceIn(0f, (sourceHeight - 1).toFloat())
            val y0 = sy.toInt()
            val y1 = (y0 + 1).coerceAtMost(sourceHeight - 1)
            val fy = sy - y0
            for (x in 0 until targetWidth) {
                val sx = ((x + 0.5f) * scaleX - 0.5f)
                    .coerceIn(0f, (sourceWidth - 1).toFloat())
                val x0 = sx.toInt()
                val x1 = (x0 + 1).coerceAtMost(sourceWidth - 1)
                val fx = sx - x0
                val a = source[y0 * sourceWidth + x0].toInt() and 0xFF
                val b = source[y0 * sourceWidth + x1].toInt() and 0xFF
                val c = source[y1 * sourceWidth + x0].toInt() and 0xFF
                val d = source[y1 * sourceWidth + x1].toInt() and 0xFF
                val top = a + (b - a) * fx
                val bottom = c + (d - c) * fx
                output[y * targetWidth + x] =
                    (top + (bottom - top) * fy).toInt().coerceIn(0,255).toByte()
            }
        }
        return output
    }

    private fun handleError(error: RuntimeException) {
        Log.w(TAG, "MediaPipe live segmentation error", error)
        val frame = pendingFrame.getAndSet(null)
        if (frame != null) releaseFrame(frame, invokeCompletion = true)
        disableModel()
        onFailure("Advanced segmentation error · using standard person segmentation")
    }

    private fun releaseFrame(frame: PendingFrame, invokeCompletion: Boolean) {
        runCatching { frame.modelImage.close() }
        if (frame.modelBitmap !== frame.sourceBitmap && !frame.modelBitmap.isRecycled) {
            frame.modelBitmap.recycle()
        }
        if (invokeCompletion) frame.completion()
    }

    private fun disableModel() {
        model.getAndSet(null)?.let { active ->
            runCatching { active.close() }
        }
    }

    private fun makeUprightCopy(source: Bitmap, rotationDegrees: Int): Bitmap {
        val rotation = ((rotationDegrees % 360) + 360) % 360
        if (rotation == 0) {
            return source.copy(Bitmap.Config.ARGB_8888, false)
                ?: throw IllegalStateException("Could not copy camera frame")
        }
        val matrix = Matrix().apply { postRotate(rotation.toFloat()) }
        return Bitmap.createBitmap(
            source, 0, 0, source.width, source.height, matrix, true
        )
    }

    private fun ensureModelFile(): File {
        val modelDirectory = File(appContext.filesDir, "vision-models")
        if (!modelDirectory.exists() && !modelDirectory.mkdirs()) {
            throw IllegalStateException("Could not create model directory")
        }

        val destination = File(modelDirectory, MODEL_FILENAME)
        if (destination.exists() && sha256(destination) == MODEL_SHA256) return destination
        if (destination.exists()) destination.delete()

        val temporary = File(modelDirectory, "$MODEL_FILENAME.download")
        val connection = (URL(MODEL_URL).openConnection() as HttpURLConnection).apply {
            connectTimeout = 20_000
            readTimeout = 60_000
            instanceFollowRedirects = true
            setRequestProperty("User-Agent", "BlurVideo/1.0 Android")
        }

        try {
            connection.connect()
            if (connection.responseCode !in 200..299) {
                throw IllegalStateException("Model server returned HTTP ${connection.responseCode}")
            }
            val digest = MessageDigest.getInstance("SHA-256")
            BufferedInputStream(connection.inputStream).use { input ->
                BufferedOutputStream(FileOutputStream(temporary)).use { output ->
                    val buffer = ByteArray(64 * 1024)
                    while (true) {
                        val count = input.read(buffer)
                        if (count < 0) break
                        digest.update(buffer, 0, count)
                        output.write(buffer, 0, count)
                    }
                    output.flush()
                }
            }

            val actualHash = digest.digest().joinToString("") { "%02x".format(it) }
            if (!actualHash.equals(MODEL_SHA256, ignoreCase = true)) {
                throw SecurityException("Downloaded model checksum did not match")
            }
            if (!temporary.renameTo(destination)) {
                FileInputStream(temporary).use { input ->
                    FileOutputStream(destination).use { output -> input.copyTo(output) }
                }
                temporary.delete()
            }
            return destination
        } finally {
            connection.disconnect()
            if (temporary.exists()) temporary.delete()
        }
    }

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        FileInputStream(file).use { input ->
            val buffer = ByteArray(64 * 1024)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    fun close() {
        if (!closed.compareAndSet(false, true)) return
        downloadExecutor.shutdownNow()
        pendingFrame.getAndSet(null)?.let { releaseFrame(it, invokeCompletion = true) }
        model.getAndSet(null)?.let { runCatching { it.close() } }
    }

    companion object {
        private const val TAG = "MediaPipePortraitSegmenter"
        private const val MODEL_FILENAME = "selfie_multiclass_256x256.tflite"
        private const val MODEL_URL =
            "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"
        private const val MODEL_SHA256 =
            "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"
    }
}
