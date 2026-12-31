package com.example.blurvideo

import android.content.Context
import android.graphics.Bitmap
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.GLUtils
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.atomic.AtomicReference
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.max

data class TrackedObjectBox(
    val trackingId: Int?,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float
)

private data class SegmentedFrame(
    val bitmap: Bitmap,
    val mask: ByteArray,
    val maskWidth: Int,
    val maskHeight: Int,
    val trackingBoxes: List<TrackedObjectBox>
)

/**
 * GPU compositor for the segmented camera frame.
 *
 * Blur is performed at half resolution using two separable Gaussian passes:
 * horizontal -> vertical -> final foreground composite. This gives a much
 * smoother blur than the previous 9-sample cross while reducing the number
 * of pixels processed by the blur passes.
 */
class PortraitBlurSurface(context: Context) : GLSurfaceView(context) {
    private val renderer = PortraitBlurRenderer()

    init {
        setEGLContextClientVersion(2)
        preserveEGLContextOnPause = true
        setRenderer(renderer)
        renderMode = RENDERMODE_WHEN_DIRTY
    }

    fun submitFrame(
        bitmap: Bitmap,
        mask: ByteArray,
        maskWidth: Int,
        maskHeight: Int,
        trackingBoxes: List<TrackedObjectBox>
    ) {
        renderer.submit(SegmentedFrame(bitmap, mask, maskWidth, maskHeight, trackingBoxes))
        requestRender()
    }

    fun release() {
        renderer.clearPending()
        onPause()
    }
}

private class PortraitBlurRenderer : GLSurfaceView.Renderer {
    private val pending = AtomicReference<SegmentedFrame?>(null)

    private var compositeProgram = 0
    private var blurProgram = 0
    private var overlayProgram = 0

    private var cameraTexture = 0
    private var maskTexture = 0
    private var blurTextures = IntArray(2)
    private var blurFramebuffers = IntArray(2)

    private var surfaceWidth = 1
    private var surfaceHeight = 1
    private var cameraWidth = 0
    private var cameraHeight = 0
    private var maskWidth = 0
    private var maskHeight = 0
    private var blurWidth = 0
    private var blurHeight = 0

    private var maskUploadBuffer: ByteBuffer? = null
    private lateinit var quadBuffer: FloatBuffer

    private var compositePositionLocation = -1
    private var compositeTexCoordLocation = -1
    private var cameraLocation = -1
    private var maskLocation = -1
    private var blurredLocation = -1
    private var maskTexelLocation = -1
    private var imageAspectLocation = -1
    private var viewAspectLocation = -1

    private var blurPositionLocation = -1
    private var blurTexCoordLocation = -1
    private var blurInputLocation = -1
    private var blurTexelLocation = -1
    private var blurDirectionLocation = -1
    private var blurRadiusLocation = -1
    private var overlayPositionLocation = -1
    private var overlayColorLocation = -1
    private lateinit var overlayBuffer: FloatBuffer

    fun submit(frame: SegmentedFrame) {
        pending.getAndSet(frame)?.bitmap?.recycle()
    }

    fun clearPending() {
        pending.getAndSet(null)?.bitmap?.recycle()
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES20.glClearColor(0f, 0f, 0f, 1f)

        compositeProgram = createProgram(VERTEX_SHADER, COMPOSITE_SHADER)
        blurProgram = createProgram(VERTEX_SHADER, BLUR_SHADER)
        overlayProgram = createProgram(OVERLAY_VERTEX_SHADER, OVERLAY_FRAGMENT_SHADER)

        val cameraAndMask = IntArray(2)
        GLES20.glGenTextures(2, cameraAndMask, 0)
        cameraTexture = cameraAndMask[0]
        maskTexture = cameraAndMask[1]
        configureTexture(cameraTexture)
        configureTexture(maskTexture)

        compositePositionLocation = GLES20.glGetAttribLocation(compositeProgram, "aPosition")
        compositeTexCoordLocation = GLES20.glGetAttribLocation(compositeProgram, "aTexCoord")
        cameraLocation = GLES20.glGetUniformLocation(compositeProgram, "uCamera")
        maskLocation = GLES20.glGetUniformLocation(compositeProgram, "uMask")
        blurredLocation = GLES20.glGetUniformLocation(compositeProgram, "uBlurred")
        maskTexelLocation = GLES20.glGetUniformLocation(compositeProgram, "uMaskTexel")
        imageAspectLocation = GLES20.glGetUniformLocation(compositeProgram, "uImageAspect")
        viewAspectLocation = GLES20.glGetUniformLocation(compositeProgram, "uViewAspect")

        blurPositionLocation = GLES20.glGetAttribLocation(blurProgram, "aPosition")
        blurTexCoordLocation = GLES20.glGetAttribLocation(blurProgram, "aTexCoord")
        blurInputLocation = GLES20.glGetUniformLocation(blurProgram, "uInput")
        blurTexelLocation = GLES20.glGetUniformLocation(blurProgram, "uTexel")
        blurDirectionLocation = GLES20.glGetUniformLocation(blurProgram, "uDirection")
        blurRadiusLocation = GLES20.glGetUniformLocation(blurProgram, "uRadius")

        overlayPositionLocation = GLES20.glGetAttribLocation(overlayProgram, "aPosition")
        overlayColorLocation = GLES20.glGetUniformLocation(overlayProgram, "uColor")
        overlayBuffer = ByteBuffer.allocateDirect(8 * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()

        val vertices = floatArrayOf(
            -1f, -1f, 0f, 1f,
             1f, -1f, 1f, 1f,
            -1f,  1f, 0f, 0f,
             1f,  1f, 1f, 0f
        )
        quadBuffer = ByteBuffer.allocateDirect(vertices.size * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
            .apply { put(vertices); position(0) }

        // An EGL context recreation invalidates all previous GPU allocations.
        blurTextures = IntArray(2)
        blurFramebuffers = IntArray(2)
        cameraWidth = 0
        cameraHeight = 0
        maskWidth = 0
        maskHeight = 0
        blurWidth = 0
        blurHeight = 0
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        surfaceWidth = width.coerceAtLeast(1)
        surfaceHeight = height.coerceAtLeast(1)
        GLES20.glViewport(0, 0, surfaceWidth, surfaceHeight)
    }

    override fun onDrawFrame(gl: GL10?) {
        val frame = pending.getAndSet(null) ?: run {
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)
            return
        }

        try {
            uploadCameraFrame(frame.bitmap)
            uploadMask(frame.mask, frame.maskWidth, frame.maskHeight)
            ensureBlurTargets(frame.bitmap.width, frame.bitmap.height)

            // Pass 1: downsample + horizontal Gaussian.
            renderBlurPass(
                sourceTexture = cameraTexture,
                targetFramebuffer = blurFramebuffers[0],
                directionX = 1f,
                directionY = 0f
            )

            // Pass 2: vertical Gaussian at half resolution.
            renderBlurPass(
                sourceTexture = blurTextures[0],
                targetFramebuffer = blurFramebuffers[1],
                directionX = 0f,
                directionY = 1f
            )

            // Final pass: sharp subject over the blurred background.
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
            GLES20.glViewport(0, 0, surfaceWidth, surfaceHeight)
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)
            GLES20.glUseProgram(compositeProgram)

            GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, cameraTexture)
            GLES20.glActiveTexture(GLES20.GL_TEXTURE1)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, maskTexture)
            GLES20.glActiveTexture(GLES20.GL_TEXTURE2)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, blurTextures[1])

            GLES20.glUniform1i(cameraLocation, 0)
            GLES20.glUniform1i(maskLocation, 1)
            GLES20.glUniform1i(blurredLocation, 2)
            GLES20.glUniform2f(
                maskTexelLocation,
                1f / frame.maskWidth.coerceAtLeast(1),
                1f / frame.maskHeight.coerceAtLeast(1)
            )
            GLES20.glUniform1f(
                imageAspectLocation,
                frame.bitmap.width.toFloat() / frame.bitmap.height
            )
            GLES20.glUniform1f(
                viewAspectLocation,
                surfaceWidth.toFloat() / surfaceHeight
            )

            drawQuad(compositePositionLocation, compositeTexCoordLocation)
            drawTrackingBoxes(
                frame.trackingBoxes,
                frame.bitmap.width,
                frame.bitmap.height
            )
        } catch (error: Exception) {
            android.util.Log.e("BlurVideo", "GPU compositor failed", error)
        } finally {
            // Always return to the window framebuffer in case a blur pass fails.
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
            GLES20.glViewport(0, 0, surfaceWidth, surfaceHeight)
            frame.bitmap.recycle()
        }
    }

    private fun uploadCameraFrame(bitmap: Bitmap) {
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, cameraTexture)
        if (bitmap.width != cameraWidth || bitmap.height != cameraHeight) {
            GLUtils.texImage2D(GLES20.GL_TEXTURE_2D, 0, bitmap, 0)
            cameraWidth = bitmap.width
            cameraHeight = bitmap.height
        } else {
            GLUtils.texSubImage2D(GLES20.GL_TEXTURE_2D, 0, 0, 0, bitmap)
        }
    }

    private fun uploadMask(mask: ByteArray, width: Int, height: Int) {
        GLES20.glActiveTexture(GLES20.GL_TEXTURE1)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, maskTexture)

        var buffer = maskUploadBuffer
        if (buffer == null || buffer.capacity() != mask.size) {
            buffer = ByteBuffer.allocateDirect(mask.size).order(ByteOrder.nativeOrder())
            maskUploadBuffer = buffer
        }
        buffer.clear()
        buffer.put(mask)
        buffer.position(0)

        GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1)
        if (width != maskWidth || height != maskHeight) {
            GLES20.glTexImage2D(
                GLES20.GL_TEXTURE_2D, 0, GLES20.GL_LUMINANCE,
                width, height, 0,
                GLES20.GL_LUMINANCE, GLES20.GL_UNSIGNED_BYTE, buffer
            )
            maskWidth = width
            maskHeight = height
        } else {
            GLES20.glTexSubImage2D(
                GLES20.GL_TEXTURE_2D, 0, 0, 0,
                width, height,
                GLES20.GL_LUMINANCE, GLES20.GL_UNSIGNED_BYTE, buffer
            )
        }
    }

    private fun ensureBlurTargets(sourceWidth: Int, sourceHeight: Int) {
        val targetWidth = max(1, sourceWidth / 2)
        val targetHeight = max(1, sourceHeight / 2)
        if (targetWidth == blurWidth &&
            targetHeight == blurHeight &&
            blurTextures.all { it != 0 } &&
            blurFramebuffers.all { it != 0 }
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
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, blurTextures[index])
            configureBoundTexture()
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

    private fun renderBlurPass(
        sourceTexture: Int,
        targetFramebuffer: Int,
        directionX: Float,
        directionY: Float
    ) {
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, targetFramebuffer)
        GLES20.glViewport(0, 0, blurWidth, blurHeight)
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)
        GLES20.glUseProgram(blurProgram)

        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, sourceTexture)
        GLES20.glUniform1i(blurInputLocation, 0)
        GLES20.glUniform2f(
            blurTexelLocation,
            1f / blurWidth.coerceAtLeast(1),
            1f / blurHeight.coerceAtLeast(1)
        )
        GLES20.glUniform2f(blurDirectionLocation, directionX, directionY)
        GLES20.glUniform1f(blurRadiusLocation, BLUR_RADIUS)

        drawQuad(blurPositionLocation, blurTexCoordLocation)
    }

    private fun drawTrackingBoxes(
        boxes: List<TrackedObjectBox>,
        imageWidth: Int,
        imageHeight: Int
    ) {
        if (boxes.isEmpty()) return

        val imageAspect = imageWidth.toFloat() / imageHeight.coerceAtLeast(1)
        val viewAspect = surfaceWidth.toFloat() / surfaceHeight.coerceAtLeast(1)
        val cropX = if (imageAspect > viewAspect) viewAspect / imageAspect else 1f
        val cropY = if (imageAspect > viewAspect) 1f else imageAspect / viewAspect

        GLES20.glUseProgram(overlayProgram)
        GLES20.glUniform4f(overlayColorLocation, 0.20f, 0.96f, 0.63f, 1f)
        GLES20.glLineWidth(2f)
        GLES20.glEnableVertexAttribArray(overlayPositionLocation)

        for (box in boxes) {
            fun toScreenX(value: Float): Float {
                val uv = 0.5f + (value.coerceIn(0f, 1f) - 0.5f) * cropX
                return uv * 2f - 1f
            }
            fun toScreenY(value: Float): Float {
                val uv = 0.5f + (value.coerceIn(0f, 1f) - 0.5f) * cropY
                return 1f - uv * 2f
            }

            val left = toScreenX(box.left)
            val right = toScreenX(box.right)
            val top = toScreenY(box.top)
            val bottom = toScreenY(box.bottom)

            overlayBuffer.position(0)
            overlayBuffer.put(
                floatArrayOf(
                    left, top,
                    right, top,
                    right, bottom,
                    left, bottom
                )
            )
            overlayBuffer.position(0)
            GLES20.glVertexAttribPointer(
                overlayPositionLocation,
                2,
                GLES20.GL_FLOAT,
                false,
                0,
                overlayBuffer
            )
            GLES20.glDrawArrays(GLES20.GL_LINE_LOOP, 0, 4)
        }

        GLES20.glDisableVertexAttribArray(overlayPositionLocation)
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

    private fun configureTexture(texture: Int) {
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texture)
        configureBoundTexture()
    }

    private fun configureBoundTexture() {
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

    private fun createProgram(vertex: String, fragment: String): Int {
        fun compile(type: Int, source: String): Int {
            val shader = GLES20.glCreateShader(type)
            GLES20.glShaderSource(shader, source)
            GLES20.glCompileShader(shader)
            val status = IntArray(1)
            GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, status, 0)
            check(status[0] == GLES20.GL_TRUE) {
                "Shader compile failed: " + GLES20.glGetShaderInfoLog(shader)
            }
            return shader
        }

        val vertexShader = compile(GLES20.GL_VERTEX_SHADER, vertex)
        val fragmentShader = compile(GLES20.GL_FRAGMENT_SHADER, fragment)
        val linked = GLES20.glCreateProgram()
        GLES20.glAttachShader(linked, vertexShader)
        GLES20.glAttachShader(linked, fragmentShader)
        GLES20.glLinkProgram(linked)
        val status = IntArray(1)
        GLES20.glGetProgramiv(linked, GLES20.GL_LINK_STATUS, status, 0)
        check(status[0] == GLES20.GL_TRUE) {
            "Program link failed: " + GLES20.glGetProgramInfoLog(linked)
        }
        GLES20.glDeleteShader(vertexShader)
        GLES20.glDeleteShader(fragmentShader)
        return linked
    }

    companion object {
        private const val BLUR_RADIUS = 1.65f

        private const val VERTEX_SHADER = """
            attribute vec2 aPosition;
            attribute vec2 aTexCoord;
            varying vec2 vTexCoord;
            void main() {
                gl_Position = vec4(aPosition, 0.0, 1.0);
                vTexCoord = aTexCoord;
            }
        """

        private const val OVERLAY_VERTEX_SHADER = """
            attribute vec2 aPosition;
            void main() {
                gl_Position = vec4(aPosition, 0.0, 1.0);
            }
        """

        private const val OVERLAY_FRAGMENT_SHADER = """
            precision mediump float;
            uniform vec4 uColor;
            void main() {
                gl_FragColor = uColor;
            }
        """

        private const val BLUR_SHADER = """
            precision mediump float;
            varying vec2 vTexCoord;
            uniform sampler2D uInput;
            uniform vec2 uTexel;
            uniform vec2 uDirection;
            uniform float uRadius;

            void main() {
                vec2 stepSize = uDirection * uTexel * uRadius;
                vec4 color = texture2D(uInput, vTexCoord) * 0.227027;
                color += texture2D(uInput, vTexCoord + stepSize * 1.0) * 0.1945946;
                color += texture2D(uInput, vTexCoord - stepSize * 1.0) * 0.1945946;
                color += texture2D(uInput, vTexCoord + stepSize * 2.0) * 0.1216216;
                color += texture2D(uInput, vTexCoord - stepSize * 2.0) * 0.1216216;
                color += texture2D(uInput, vTexCoord + stepSize * 3.0) * 0.054054;
                color += texture2D(uInput, vTexCoord - stepSize * 3.0) * 0.054054;
                color += texture2D(uInput, vTexCoord + stepSize * 4.0) * 0.016216;
                color += texture2D(uInput, vTexCoord - stepSize * 4.0) * 0.016216;
                gl_FragColor = color;
            }
        """

        private const val COMPOSITE_SHADER = """
            precision highp float;
            varying vec2 vTexCoord;
            uniform sampler2D uCamera;
            uniform sampler2D uMask;
            uniform sampler2D uBlurred;
            uniform vec2 uMaskTexel;
            uniform float uImageAspect;
            uniform float uViewAspect;

            void main() {
                vec2 uv = vTexCoord;
                if (uImageAspect > uViewAspect) {
                    float visible = uViewAspect / uImageAspect;
                    uv.x = (uv.x - 0.5) * visible + 0.5;
                } else {
                    float visible = uImageAspect / uViewAspect;
                    uv.y = (uv.y - 0.5) * visible + 0.5;
                }

                vec3 sharp = texture2D(uCamera, uv).rgb;
                vec3 blurred = texture2D(uBlurred, uv).rgb;

                // A small 5-tap mask filter reduces isolated mask noise and
                // gives the subject boundary a softer transition.
                float confidence = texture2D(uMask, uv).r * 0.50;
                confidence += texture2D(uMask, uv + vec2(uMaskTexel.x, 0.0)).r * 0.125;
                confidence += texture2D(uMask, uv - vec2(uMaskTexel.x, 0.0)).r * 0.125;
                confidence += texture2D(uMask, uv + vec2(0.0, uMaskTexel.y)).r * 0.125;
                confidence += texture2D(uMask, uv - vec2(0.0, uMaskTexel.y)).r * 0.125;

                float foreground = smoothstep(0.34, 0.66, confidence);
                gl_FragColor = vec4(mix(blurred, sharp, foreground), 1.0);
            }
        """
    }
}
