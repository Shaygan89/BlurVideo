package com.example.blurvideo

import android.graphics.SurfaceTexture
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLDisplay
import android.opengl.EGLExt
import android.opengl.EGLSurface
import android.opengl.GLES11Ext
import android.opengl.GLES20
import android.opengl.Matrix
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.util.Size
import android.view.Surface
import androidx.camera.core.SurfaceOutput
import androidx.camera.core.SurfaceProcessor
import androidx.camera.core.SurfaceRequest
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.Executor
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.max

private data class MaskFrame(
    val bytes: ByteArray,
    val width: Int,
    val height: Int,
    val sequence: Long
)

private data class DepthFrame(
    val bytes: ByteArray,
    val width: Int,
    val height: Int,
    val sequence: Long
)

/**
 * CameraX GPU effect processor.
 *
 * Camera frames stay in an external OES texture. ML Kit supplies only a small
 * confidence mask through ImageAnalysis; no camera Bitmap is created or copied
 * through the CPU. The same GL effect is sent to Preview and VideoCapture, so
 * the saved MP4 contains the blurred image users see in the viewfinder.
 */
class PortraitBlurProcessor : SurfaceProcessor {
    private val glThread = HandlerThread("portrait-blur-gl").apply { start() }
    private val glHandler = Handler(glThread.looper)
    private val glExecutor = Executor { command -> glHandler.post(command) }
    private val released = AtomicBoolean(false)
    private val latestMask = AtomicReference<MaskFrame?>(null)
    private val latestDepth = AtomicReference<DepthFrame?>(null)
    private var maskSequence = 0L
    private var uploadedMaskSequence = -1L
    private var depthSequence = 0L
    private var uploadedDepthSequence = -1L

    private var eglDisplay: EGLDisplay = EGL14.EGL_NO_DISPLAY
    private var eglConfig: EGLConfig? = null
    private var eglContext = EGL14.EGL_NO_CONTEXT
    private var eglPbuffer = EGL14.EGL_NO_SURFACE
    private var eglReady = false

    private var inputTexture = 0
    private var inputSurfaceTexture: SurfaceTexture? = null
    private var inputSurface: Surface? = null
    private var inputSize: Size? = null
    private val textureMatrix = FloatArray(16)
    private val outputMatrix = FloatArray(16)
    private val inverseTextureMatrix = FloatArray(16)
    private val blurMatrix = FloatArray(16)

    private val outputs = LinkedHashMap<SurfaceOutput, EGLSurface>()

    private var externalBlurProgram = 0
    private var textureBlurProgram = 0
    private var compositeProgram = 0
    private var maskTexture = 0
    private var depthTexture = 0
    private var blurTextures = IntArray(2)
    private var blurFramebuffers = IntArray(2)

    private var maskWidth = 0
    private var maskHeight = 0
    private var depthWidth = 0
    private var depthHeight = 0
    private var blurWidth = 0
    private var blurHeight = 0
    private var maskUploadBuffer: ByteBuffer? = null
    private var depthUploadBuffer: ByteBuffer? = null
    private var hasMask = false
    private var hasDepth = false

    private val quadData = floatArrayOf(
        -1f, -1f, 0f, 0f,
         1f, -1f, 1f, 0f,
        -1f,  1f, 0f, 1f,
         1f,  1f, 1f, 1f
    )
    private val quadBuffer: FloatBuffer =
        ByteBuffer.allocateDirect(quadData.size * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
            .put(quadData).apply { position(0) }

    private var blurPositionLocation = -1
    private var blurTexCoordLocation = -1
    private var externalInputLocation = -1
    private var externalMatrixLocation = -1
    private var externalTexelLocation = -1
    private var externalDirectionLocation = -1
    private var externalRadiusLocation = -1

    private var textureInputLocation = -1
    private var textureTexelLocation = -1
    private var textureDirectionLocation = -1
    private var textureRadiusLocation = -1
    private var texturePositionLocation = -1
    private var textureCoordLocation = -1

    private var compositePositionLocation = -1
    private var compositeCoordLocation = -1
    private var compositeCameraLocation = -1
    private var compositeBlurLocation = -1
    private var compositeMaskLocation = -1
    private var compositeDepthLocation = -1
    private var compositeCameraMatrixLocation = -1
    private var compositeBlurMatrixLocation = -1
    private var compositeMaskTexelLocation = -1
    private var compositeHasMaskLocation = -1
    private var compositeHasDepthLocation = -1

    /** Called by ImageAnalysis; the GL thread uploads the newest mask once. */
    fun submitMask(bytes: ByteArray, width: Int, height: Int) {
        if (released.get() || width <= 0 || height <= 0 || bytes.size != width * height) return
        val sequence = synchronized(this) { ++maskSequence }
        latestMask.set(MaskFrame(bytes, width, height, sequence))
    }

    fun submitDepth(bytes: ByteArray, width: Int, height: Int) {
        if (released.get() || width <= 0 || height <= 0 || bytes.size != width * height) return
        val sequence = synchronized(this) { ++depthSequence }
        latestDepth.set(DepthFrame(bytes, width, height, sequence))
    }

    fun clearDepth() {
        latestDepth.set(null)
    }

    override fun onInputSurface(request: SurfaceRequest) {
        if (released.get()) {
            request.willNotProvideSurface()
            return
        }
        glHandler.post {
            if (released.get()) {
                request.willNotProvideSurface()
                return@post
            }
            try {
                ensureEgl()
                releaseInput()
                inputTexture = createExternalTexture()
                inputSize = request.resolution
                val texture = SurfaceTexture(inputTexture).apply {
                    setDefaultBufferSize(request.resolution.width, request.resolution.height)
                }
                val surface = Surface(texture)
                inputSurfaceTexture = texture
                inputSurface = surface

                request.provideSurface(surface, glExecutor) {
                    glHandler.post { releaseInput() }
                }
                texture.setOnFrameAvailableListener({ onFrameAvailable() }, glHandler)
            } catch (error: Exception) {
                Log.e(TAG, "Unable to create CameraX input surface", error)
                request.willNotProvideSurface()
            }
        }
    }

    override fun onOutputSurface(surfaceOutput: SurfaceOutput) {
        if (released.get()) {
            surfaceOutput.close()
            return
        }
        glHandler.post {
            if (released.get()) {
                surfaceOutput.close()
                return@post
            }
            try {
                ensureEgl()
                val surface = surfaceOutput.getSurface(glExecutor) { event ->
                    if (event.eventCode == SurfaceOutput.Event.EVENT_REQUEST_CLOSE) {
                        glHandler.post { removeOutput(surfaceOutput) }
                    }
                }
                val config = checkNotNull(eglConfig)
                val eglSurface = EGL14.eglCreateWindowSurface(
                    eglDisplay,
                    config,
                    surface,
                    intArrayOf(EGL14.EGL_NONE),
                    0
                )
                check(eglSurface != null && eglSurface != EGL14.EGL_NO_SURFACE) {
                    "Unable to create CameraX output EGL surface; EGL error 0x" +
                        Integer.toHexString(EGL14.eglGetError())
                }
                outputs[surfaceOutput] = eglSurface
            } catch (error: Exception) {
                Log.e(TAG, "Unable to create CameraX output surface", error)
                surfaceOutput.close()
            }
        }
    }

    private fun onFrameAvailable() {
        val texture = inputSurfaceTexture ?: return
        try {
            makeCurrent(eglPbuffer, eglPbuffer)
            texture.updateTexImage()
            texture.getTransformMatrix(textureMatrix)
        } catch (error: Exception) {
            Log.w(TAG, "Unable to acquire camera frame", error)
            return
        }

        val size = inputSize ?: return
        try {
            uploadLatestMask()
            uploadLatestDepth()
            if (hasMask) {
                ensureBlurTargets(size.width, size.height)
                renderHorizontalBlur()
                renderVerticalBlur()
            }

            val timestamp = texture.timestamp
            for ((output, eglSurface) in outputs.toMap()) {
                if (!makeCurrent(eglSurface, eglSurface)) continue
                val outputSize = output.size
                GLES20.glViewport(0, 0, outputSize.width, outputSize.height)

                // CameraX combines the SurfaceTexture transform with the
                // crop/rotation needed by this particular output surface.
                output.updateTransformMatrix(outputMatrix, textureMatrix)
                if (!Matrix.invertM(
                        inverseTextureMatrix, 0, textureMatrix, 0
                    )
                ) {
                    Matrix.setIdentityM(inverseTextureMatrix, 0)
                }
                Matrix.multiplyMM(
                    blurMatrix, 0, inverseTextureMatrix, 0, outputMatrix, 0
                )

                renderComposite()
                EGLExt.eglPresentationTimeANDROID(eglDisplay, eglSurface, timestamp)
                EGL14.eglSwapBuffers(eglDisplay, eglSurface)
            }
        } catch (error: Exception) {
            Log.e(TAG, "GPU frame processing failed", error)
        }
    }

    private fun ensureEgl() {
        if (eglReady) return

        eglDisplay = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        check(eglDisplay != EGL14.EGL_NO_DISPLAY) { "eglGetDisplay failed" }
        val major = IntArray(1)
        val minor = IntArray(1)
        check(EGL14.eglInitialize(eglDisplay, major, 0, minor, 0)) {
            "eglInitialize failed"
        }

        // CameraX VideoCapture provides a MediaCodec input surface. The
        // recordable flag makes this EGL config compatible with that surface.
        val configAttributes = intArrayOf(
            EGL14.EGL_RED_SIZE, 8,
            EGL14.EGL_GREEN_SIZE, 8,
            EGL14.EGL_BLUE_SIZE, 8,
            EGL14.EGL_ALPHA_SIZE, 8,
            EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
            EGL_RECORDABLE_ANDROID, 1,
            EGL14.EGL_SURFACE_TYPE,
            EGL14.EGL_WINDOW_BIT or EGL14.EGL_PBUFFER_BIT,
            EGL14.EGL_NONE
        )
        val configs = arrayOfNulls<EGLConfig>(1)
        val count = IntArray(1)
        check(
            EGL14.eglChooseConfig(
                eglDisplay, configAttributes, 0, configs, 0, 1, count, 0
            ) && count[0] > 0
        ) { "No recordable EGL config is available" }
        eglConfig = configs[0]

        val config = checkNotNull(eglConfig)
        eglContext = EGL14.eglCreateContext(
            eglDisplay,
            config,
            EGL14.EGL_NO_CONTEXT,
            intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE),
            0
        )
        check(eglContext != EGL14.EGL_NO_CONTEXT) { "eglCreateContext failed" }

        eglPbuffer = EGL14.eglCreatePbufferSurface(
            eglDisplay,
            config,
            intArrayOf(
                EGL14.EGL_WIDTH, 1,
                EGL14.EGL_HEIGHT, 1,
                EGL14.EGL_NONE
            ),
            0
        )
        check(eglPbuffer != EGL14.EGL_NO_SURFACE) { "eglCreatePbufferSurface failed" }
        makeCurrent(eglPbuffer, eglPbuffer)

        externalBlurProgram = createProgram(BLUR_EXTERNAL_VERTEX, BLUR_EXTERNAL_FRAGMENT)
        textureBlurProgram = createProgram(BLUR_TEXTURE_VERTEX, BLUR_TEXTURE_FRAGMENT)
        compositeProgram = createProgram(COMPOSITE_VERTEX, COMPOSITE_FRAGMENT)

        blurPositionLocation = GLES20.glGetAttribLocation(externalBlurProgram, "aPosition")
        blurTexCoordLocation = GLES20.glGetAttribLocation(externalBlurProgram, "aTexCoord")
        externalInputLocation = GLES20.glGetUniformLocation(externalBlurProgram, "uInput")
        externalMatrixLocation = GLES20.glGetUniformLocation(externalBlurProgram, "uTexMatrix")
        externalTexelLocation = GLES20.glGetUniformLocation(externalBlurProgram, "uTexel")
        externalDirectionLocation = GLES20.glGetUniformLocation(externalBlurProgram, "uDirection")
        externalRadiusLocation = GLES20.glGetUniformLocation(externalBlurProgram, "uRadius")

        texturePositionLocation = GLES20.glGetAttribLocation(textureBlurProgram, "aPosition")
        textureCoordLocation = GLES20.glGetAttribLocation(textureBlurProgram, "aTexCoord")
        textureInputLocation = GLES20.glGetUniformLocation(textureBlurProgram, "uInput")
        textureTexelLocation = GLES20.glGetUniformLocation(textureBlurProgram, "uTexel")
        textureDirectionLocation = GLES20.glGetUniformLocation(textureBlurProgram, "uDirection")
        textureRadiusLocation = GLES20.glGetUniformLocation(textureBlurProgram, "uRadius")

        compositePositionLocation = GLES20.glGetAttribLocation(compositeProgram, "aPosition")
        compositeCoordLocation = GLES20.glGetAttribLocation(compositeProgram, "aTexCoord")
        compositeCameraLocation = GLES20.glGetUniformLocation(compositeProgram, "uCamera")
        compositeBlurLocation = GLES20.glGetUniformLocation(compositeProgram, "uBlurred")
        compositeMaskLocation = GLES20.glGetUniformLocation(compositeProgram, "uMask")
        compositeDepthLocation = GLES20.glGetUniformLocation(compositeProgram, "uDepth")
        compositeCameraMatrixLocation = GLES20.glGetUniformLocation(compositeProgram, "uCameraMatrix")
        compositeBlurMatrixLocation = GLES20.glGetUniformLocation(compositeProgram, "uBlurMatrix")
        compositeMaskTexelLocation = GLES20.glGetUniformLocation(compositeProgram, "uMaskTexel")
        compositeHasMaskLocation = GLES20.glGetUniformLocation(compositeProgram, "uHasMask")
        compositeHasDepthLocation = GLES20.glGetUniformLocation(compositeProgram, "uHasDepth")

        maskTexture = createTexture2D()
        depthTexture = createTexture2D()
        eglReady = true
    }

    private fun makeCurrent(drawSurface: EGLSurface, readSurface: EGLSurface): Boolean {
        return EGL14.eglMakeCurrent(eglDisplay, drawSurface, readSurface, eglContext)
    }

    private fun createExternalTexture(): Int {
        val texture = IntArray(1)
        GLES20.glGenTextures(1, texture, 0)
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, texture[0])
        GLES20.glTexParameteri(
            GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR
        )
        GLES20.glTexParameteri(
            GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR
        )
        GLES20.glTexParameteri(
            GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE
        )
        GLES20.glTexParameteri(
            GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE
        )
        return texture[0]
    }

    private fun createTexture2D(): Int {
        val texture = IntArray(1)
        GLES20.glGenTextures(1, texture, 0)
        configureTexture2D(texture[0])
        return texture[0]
    }

    private fun configureTexture2D(texture: Int) {
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texture)
        GLES20.glTexParameteri(
            GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR
        )
        GLES20.glTexParameteri(
            GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR
        )
        GLES20.glTexParameteri(
            GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE
        )
        GLES20.glTexParameteri(
            GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE
        )
    }

    private fun uploadLatestMask() {
        val frame = latestMask.get() ?: run {
            hasMask = false
            return
        }
        if (frame.sequence == uploadedMaskSequence) return

        GLES20.glActiveTexture(GLES20.GL_TEXTURE2)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, maskTexture)
        var buffer = maskUploadBuffer
        if (buffer == null || buffer.capacity() != frame.bytes.size) {
            buffer = ByteBuffer.allocateDirect(frame.bytes.size).order(ByteOrder.nativeOrder())
            maskUploadBuffer = buffer
        }
        buffer.clear()
        buffer.put(frame.bytes)
        buffer.position(0)
        GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1)

        if (frame.width != maskWidth || frame.height != maskHeight) {
            GLES20.glTexImage2D(
                GLES20.GL_TEXTURE_2D,
                0,
                GLES20.GL_LUMINANCE,
                frame.width,
                frame.height,
                0,
                GLES20.GL_LUMINANCE,
                GLES20.GL_UNSIGNED_BYTE,
                buffer
            )
            maskWidth = frame.width
            maskHeight = frame.height
        } else {
            GLES20.glTexSubImage2D(
                GLES20.GL_TEXTURE_2D,
                0,
                0,
                0,
                frame.width,
                frame.height,
                GLES20.GL_LUMINANCE,
                GLES20.GL_UNSIGNED_BYTE,
                buffer
            )
        }
        uploadedMaskSequence = frame.sequence
        hasMask = true
    }

    private fun uploadLatestDepth() {
        val frame = latestDepth.get() ?: run {
            hasDepth = false
            return
        }
        if (frame.sequence == uploadedDepthSequence) return

        GLES20.glActiveTexture(GLES20.GL_TEXTURE3)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, depthTexture)
        var buffer = depthUploadBuffer
        if (buffer == null || buffer.capacity() != frame.bytes.size) {
            buffer = ByteBuffer.allocateDirect(frame.bytes.size).order(ByteOrder.nativeOrder())
            depthUploadBuffer = buffer
        }
        buffer.clear()
        buffer.put(frame.bytes)
        buffer.position(0)
        GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1)

        if (frame.width != depthWidth || frame.height != depthHeight) {
            GLES20.glTexImage2D(
                GLES20.GL_TEXTURE_2D, 0, GLES20.GL_LUMINANCE,
                frame.width, frame.height, 0,
                GLES20.GL_LUMINANCE, GLES20.GL_UNSIGNED_BYTE, buffer
            )
            depthWidth = frame.width
            depthHeight = frame.height
        } else {
            GLES20.glTexSubImage2D(
                GLES20.GL_TEXTURE_2D, 0, 0, 0,
                frame.width, frame.height,
                GLES20.GL_LUMINANCE, GLES20.GL_UNSIGNED_BYTE, buffer
            )
        }
        uploadedDepthSequence = frame.sequence
        hasDepth = true
    }

    private fun ensureBlurTargets(sourceWidth: Int, sourceHeight: Int) {
        val targetWidth = max(1, sourceWidth / 2)
        val targetHeight = max(1, sourceHeight / 2)
        if (targetWidth == blurWidth && targetHeight == blurHeight &&
            blurTextures.all { it != 0 } && blurFramebuffers.all { it != 0 }
        ) return

        if (blurTextures.any { it != 0 }) {
            GLES20.glDeleteTextures(blurTextures.size, blurTextures, 0)
        }
        if (blurFramebuffers.any { it != 0 }) {
            GLES20.glDeleteFramebuffers(blurFramebuffers.size, blurFramebuffers, 0)
        }

        blurTextures = IntArray(2)
        blurFramebuffers = IntArray(2)
        GLES20.glGenTextures(2, blurTextures, 0)
        GLES20.glGenFramebuffers(2, blurFramebuffers, 0)

        for (index in 0..1) {
            configureTexture2D(blurTextures[index])
            GLES20.glTexImage2D(
                GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA,
                targetWidth, targetHeight, 0,
                GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null
            )
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, blurFramebuffers[index])
            GLES20.glFramebufferTexture2D(
                GLES20.GL_FRAMEBUFFER,
                GLES20.GL_COLOR_ATTACHMENT0,
                GLES20.GL_TEXTURE_2D,
                blurTextures[index],
                0
            )
            check(
                GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER) ==
                    GLES20.GL_FRAMEBUFFER_COMPLETE
            ) { "Blur framebuffer is incomplete" }
        }
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
        blurWidth = targetWidth
        blurHeight = targetHeight
    }

    private fun renderHorizontalBlur() {
        val size = inputSize ?: return
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, blurFramebuffers[0])
        GLES20.glViewport(0, 0, blurWidth, blurHeight)
        GLES20.glUseProgram(externalBlurProgram)

        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, inputTexture)
        GLES20.glUniform1i(externalInputLocation, 0)
        GLES20.glUniformMatrix4fv(externalMatrixLocation, 1, false, textureMatrix, 0)
        // The destination is half-resolution. Use its texel size here
        // too, matching the previous working renderer's symmetric kernel.
        GLES20.glUniform2f(
            externalTexelLocation,
            1f / blurWidth.coerceAtLeast(1),
            1f / blurHeight.coerceAtLeast(1)
        )
        GLES20.glUniform2f(externalDirectionLocation, 1f, 0f)
        GLES20.glUniform1f(externalRadiusLocation, BLUR_RADIUS)
        drawQuad(blurPositionLocation, blurTexCoordLocation)
    }

    private fun renderVerticalBlur() {
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, blurFramebuffers[1])
        GLES20.glViewport(0, 0, blurWidth, blurHeight)
        GLES20.glUseProgram(textureBlurProgram)

        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, blurTextures[0])
        GLES20.glUniform1i(textureInputLocation, 0)
        GLES20.glUniform2f(
            textureTexelLocation,
            1f / blurWidth.coerceAtLeast(1),
            1f / blurHeight.coerceAtLeast(1)
        )
        GLES20.glUniform2f(textureDirectionLocation, 0f, 1f)
        GLES20.glUniform1f(textureRadiusLocation, BLUR_RADIUS)
        drawQuad(texturePositionLocation, textureCoordLocation)
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
    }

    private fun renderComposite() {
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
        GLES20.glClearColor(0f, 0f, 0f, 1f)
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)
        GLES20.glUseProgram(compositeProgram)

        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, inputTexture)
        GLES20.glUniform1i(compositeCameraLocation, 0)

        GLES20.glActiveTexture(GLES20.GL_TEXTURE1)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, blurTextures[1])
        GLES20.glUniform1i(compositeBlurLocation, 1)

        GLES20.glActiveTexture(GLES20.GL_TEXTURE2)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, maskTexture)
        GLES20.glUniform1i(compositeMaskLocation, 2)

        GLES20.glActiveTexture(GLES20.GL_TEXTURE3)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, depthTexture)
        GLES20.glUniform1i(compositeDepthLocation, 3)

        GLES20.glUniformMatrix4fv(
            compositeCameraMatrixLocation, 1, false, outputMatrix, 0
        )
        GLES20.glUniformMatrix4fv(
            compositeBlurMatrixLocation, 1, false, blurMatrix, 0
        )
        GLES20.glUniform2f(
            compositeMaskTexelLocation,
            1f / maskWidth.coerceAtLeast(1),
            1f / maskHeight.coerceAtLeast(1)
        )
        GLES20.glUniform1f(compositeHasMaskLocation, if (hasMask) 1f else 0f)
        GLES20.glUniform1f(compositeHasDepthLocation, if (hasDepth) 1f else 0f)

        drawQuad(compositePositionLocation, compositeCoordLocation)
    }

    private fun drawQuad(positionLocation: Int, texCoordLocation: Int) {
        quadBuffer.position(0)
        GLES20.glEnableVertexAttribArray(positionLocation)
        GLES20.glVertexAttribPointer(
            positionLocation, 2, GLES20.GL_FLOAT, false, 16, quadBuffer
        )
        quadBuffer.position(2)
        GLES20.glEnableVertexAttribArray(texCoordLocation)
        GLES20.glVertexAttribPointer(
            texCoordLocation, 2, GLES20.GL_FLOAT, false, 16, quadBuffer
        )
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
        GLES20.glDisableVertexAttribArray(positionLocation)
        GLES20.glDisableVertexAttribArray(texCoordLocation)
    }

    private fun createProgram(vertexSource: String, fragmentSource: String): Int {
        fun compile(type: Int, source: String): Int {
            val shader = GLES20.glCreateShader(type)
            GLES20.glShaderSource(shader, source)
            GLES20.glCompileShader(shader)
            val status = IntArray(1)
            GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, status, 0)
            check(status[0] == GLES20.GL_TRUE) {
                "Shader compilation failed: " + GLES20.glGetShaderInfoLog(shader)
            }
            return shader
        }

        val vertexShader = compile(GLES20.GL_VERTEX_SHADER, vertexSource)
        val fragmentShader = compile(GLES20.GL_FRAGMENT_SHADER, fragmentSource)
        val program = GLES20.glCreateProgram()
        GLES20.glAttachShader(program, vertexShader)
        GLES20.glAttachShader(program, fragmentShader)
        GLES20.glLinkProgram(program)
        val status = IntArray(1)
        GLES20.glGetProgramiv(program, GLES20.GL_LINK_STATUS, status, 0)
        check(status[0] == GLES20.GL_TRUE) {
            "Program link failed: " + GLES20.glGetProgramInfoLog(program)
        }
        GLES20.glDeleteShader(vertexShader)
        GLES20.glDeleteShader(fragmentShader)
        return program
    }

    private fun removeOutput(output: SurfaceOutput) {
        outputs.remove(output)?.let { surface ->
            EGL14.eglDestroySurface(eglDisplay, surface)
        }
        output.close()
    }

    private fun releaseInput() {
        inputSurfaceTexture?.setOnFrameAvailableListener(null)
        inputSurfaceTexture?.release()
        inputSurfaceTexture = null
        inputSurface?.release()
        inputSurface = null
        if (inputTexture != 0 && eglReady) {
            GLES20.glDeleteTextures(1, intArrayOf(inputTexture), 0)
        }
        inputTexture = 0
        inputSize = null
    }

    fun release() {
        if (!released.compareAndSet(false, true)) return
        glHandler.post {
            try {
                if (eglReady) {
                    makeCurrent(eglPbuffer, eglPbuffer)
                    releaseInput()
                    outputs.keys.toList().forEach { removeOutput(it) }
                    if (blurTextures.any { it != 0 }) {
                        GLES20.glDeleteTextures(blurTextures.size, blurTextures, 0)
                    }
                    if (blurFramebuffers.any { it != 0 }) {
                        GLES20.glDeleteFramebuffers(blurFramebuffers.size, blurFramebuffers, 0)
                    }
                    if (maskTexture != 0) {
                        GLES20.glDeleteTextures(1, intArrayOf(maskTexture), 0)
                    }
                    if (depthTexture != 0) {
                        GLES20.glDeleteTextures(1, intArrayOf(depthTexture), 0)
                    }
                    val programs = intArrayOf(
                        externalBlurProgram, textureBlurProgram, compositeProgram
                    ).filter { it != 0 }.toIntArray()
                    programs.forEach { GLES20.glDeleteProgram(it) }

                    EGL14.eglMakeCurrent(
                        eglDisplay,
                        EGL14.EGL_NO_SURFACE,
                        EGL14.EGL_NO_SURFACE,
                        EGL14.EGL_NO_CONTEXT
                    )
                    if (eglPbuffer != EGL14.EGL_NO_SURFACE) {
                        EGL14.eglDestroySurface(eglDisplay, eglPbuffer)
                    }
                    if (eglContext != EGL14.EGL_NO_CONTEXT) {
                        EGL14.eglDestroyContext(eglDisplay, eglContext)
                    }
                    EGL14.eglTerminate(eglDisplay)
                }
            } catch (error: Exception) {
                Log.w(TAG, "Error while releasing GL resources", error)
            } finally {
                eglReady = false
                glThread.quitSafely()
            }
        }
    }

    companion object {
        private const val TAG = "PortraitBlurProcessor"
        private const val EGL_RECORDABLE_ANDROID = 0x3142
        private const val BLUR_RADIUS = 6.0f

        private const val BLUR_EXTERNAL_VERTEX = """
            attribute vec2 aPosition;
            attribute vec2 aTexCoord;
            uniform mat4 uTexMatrix;
            varying vec2 vTexCoord;
            void main() {
                gl_Position = vec4(aPosition, 0.0, 1.0);
                vTexCoord = (uTexMatrix * vec4(aTexCoord, 0.0, 1.0)).xy;
            }
        """

        private const val BLUR_TEXTURE_VERTEX = """
            attribute vec2 aPosition;
            attribute vec2 aTexCoord;
            varying vec2 vTexCoord;
            void main() {
                gl_Position = vec4(aPosition, 0.0, 1.0);
                vTexCoord = aTexCoord;
            }
        """

        private const val BLUR_EXTERNAL_FRAGMENT = """
            #extension GL_OES_EGL_image_external : require
            precision mediump float;
            varying vec2 vTexCoord;
            uniform samplerExternalOES uInput;
            uniform vec2 uTexel;
            uniform vec2 uDirection;
            uniform float uRadius;
            void main() {
                vec2 stepSize = uDirection * uTexel * uRadius;
                vec4 color = texture2D(uInput, vTexCoord) * 0.227027;
                color += texture2D(uInput, vTexCoord + stepSize) * 0.1945946;
                color += texture2D(uInput, vTexCoord - stepSize) * 0.1945946;
                color += texture2D(uInput, vTexCoord + stepSize * 2.0) * 0.1216216;
                color += texture2D(uInput, vTexCoord - stepSize * 2.0) * 0.1216216;
                color += texture2D(uInput, vTexCoord + stepSize * 3.0) * 0.054054;
                color += texture2D(uInput, vTexCoord - stepSize * 3.0) * 0.054054;
                color += texture2D(uInput, vTexCoord + stepSize * 4.0) * 0.016216;
                color += texture2D(uInput, vTexCoord - stepSize * 4.0) * 0.016216;
                gl_FragColor = color;
            }
        """

        private const val BLUR_TEXTURE_FRAGMENT = """
            precision mediump float;
            varying vec2 vTexCoord;
            uniform sampler2D uInput;
            uniform vec2 uTexel;
            uniform vec2 uDirection;
            uniform float uRadius;
            void main() {
                vec2 stepSize = uDirection * uTexel * uRadius;
                vec4 color = texture2D(uInput, vTexCoord) * 0.227027;
                color += texture2D(uInput, vTexCoord + stepSize) * 0.1945946;
                color += texture2D(uInput, vTexCoord - stepSize) * 0.1945946;
                color += texture2D(uInput, vTexCoord + stepSize * 2.0) * 0.1216216;
                color += texture2D(uInput, vTexCoord - stepSize * 2.0) * 0.1216216;
                color += texture2D(uInput, vTexCoord + stepSize * 3.0) * 0.054054;
                color += texture2D(uInput, vTexCoord - stepSize * 3.0) * 0.054054;
                color += texture2D(uInput, vTexCoord + stepSize * 4.0) * 0.016216;
                color += texture2D(uInput, vTexCoord - stepSize * 4.0) * 0.016216;
                gl_FragColor = color;
            }
        """

        private const val COMPOSITE_VERTEX = """
            attribute vec2 aPosition;
            attribute vec2 aTexCoord;
            uniform mat4 uCameraMatrix;
            uniform mat4 uBlurMatrix;
            varying vec2 vCameraCoord;
            varying vec2 vBlurCoord;
            void main() {
                gl_Position = vec4(aPosition, 0.0, 1.0);
                vCameraCoord = (uCameraMatrix * vec4(aTexCoord, 0.0, 1.0)).xy;
                vBlurCoord = (uBlurMatrix * vec4(aTexCoord, 0.0, 1.0)).xy;
            }
        """

        private const val COMPOSITE_FRAGMENT = """
            #extension GL_OES_EGL_image_external : require
            precision highp float;
            varying vec2 vCameraCoord;
            varying vec2 vBlurCoord;
            uniform samplerExternalOES uCamera;
            uniform sampler2D uBlurred;
            uniform sampler2D uMask;
            uniform sampler2D uDepth;
            uniform vec2 uMaskTexel;
            uniform float uHasMask;
            uniform float uHasDepth;

            void main() {
                vec3 sharp = texture2D(uCamera, vCameraCoord).rgb;
                vec3 blurred = texture2D(uBlurred, vBlurCoord).rgb;

                if (uHasMask < 0.5) {
                    gl_FragColor = vec4(sharp, 1.0);
                    return;
                }

                vec2 t = uMaskTexel;
                float m00 = texture2D(uMask, vBlurCoord + vec2(-t.x, -t.y)).r;
                float m10 = texture2D(uMask, vBlurCoord + vec2( 0.0, -t.y)).r;
                float m20 = texture2D(uMask, vBlurCoord + vec2( t.x, -t.y)).r;
                float m01 = texture2D(uMask, vBlurCoord + vec2(-t.x,  0.0)).r;
                float m11 = texture2D(uMask, vBlurCoord).r;
                float m21 = texture2D(uMask, vBlurCoord + vec2( t.x,  0.0)).r;
                float m02 = texture2D(uMask, vBlurCoord + vec2(-t.x,  t.y)).r;
                float m12 = texture2D(uMask, vBlurCoord + vec2( 0.0,  t.y)).r;
                float m22 = texture2D(uMask, vBlurCoord + vec2( t.x,  t.y)).r;

                // A 3x3 Gaussian smooths confidence transitions; a tiny
                // one-pixel dilation protects fine edges from background halos.
                float softMask = (
                    m00 + 2.0 * m10 + m20 +
                    2.0 * m01 + 4.0 * m11 + 2.0 * m21 +
                    m02 + 2.0 * m12 + m22
                ) * 0.0625;
                float expandedMask = max(
                    m11,
                    max(max(m01, m21), max(m10, m12))
                );
                float confidence = max(softMask, expandedMask * 0.92);
                float foreground = smoothstep(0.27, 0.64, confidence);

                // Segmentation-distance fallback when the learned depth model
                // is not ready or the device cannot run LiteRT GPU inference.
                float nearbySubject = max(
                    texture2D(uMask, vBlurCoord + vec2(t.x * 8.0, 0.0)).r,
                    max(
                        texture2D(uMask, vBlurCoord - vec2(t.x * 8.0, 0.0)).r,
                        max(
                            texture2D(uMask, vBlurCoord + vec2(0.0, t.y * 8.0)).r,
                            texture2D(uMask, vBlurCoord - vec2(0.0, t.y * 8.0)).r
                        )
                    )
                );
                float relativeBackgroundDepth = clamp(1.0 - nearbySubject, 0.0, 1.0);
                float fallbackBlur = mix(
                    0.72, 1.0, smoothstep(0.15, 0.85, relativeBackgroundDepth)
                );

                // MiDaS provides a per-pixel far-background score (0..1).
                float farBackground = texture2D(uDepth, vBlurCoord).r;
                float learnedDepthBlur = mix(
                    0.58, 1.0, smoothstep(0.08, 0.82, farBackground)
                );
                float blurStrength = mix(fallbackBlur, learnedDepthBlur, uHasDepth);
                float blurAmount = (1.0 - foreground) * blurStrength;

                gl_FragColor = vec4(mix(sharp, blurred, blurAmount), 1.0);
            }
        """
    }
}
