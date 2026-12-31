package com.example.blurvideo

import android.content.Context
import android.graphics.Bitmap
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.GLUtils
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicReference
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

private data class SegmentedFrame(
    val bitmap: Bitmap,
    val mask: ByteArray,
    val maskWidth: Int,
    val maskHeight: Int
)

/**
 * Composites the sharp camera frame and its segmentation mask in one GL pass.
 * Unlike the previous PreviewView + ImageView stack, both layers originate
 * from the exact same analyzed frame.
 */
class PortraitBlurSurface(context: Context) : GLSurfaceView(context) {
    private val renderer = PortraitBlurRenderer()

    init {
        setEGLContextClientVersion(2)
        preserveEGLContextOnPause = true
        setRenderer(renderer)
        renderMode = RENDERMODE_WHEN_DIRTY
    }

    fun setBlurEnabled(enabled: Boolean) {
        renderer.setBlurEnabled(enabled)
        requestRender()
    }

    fun submitFrame(bitmap: Bitmap, mask: ByteArray, maskWidth: Int, maskHeight: Int) {
        renderer.submit(SegmentedFrame(bitmap, mask, maskWidth, maskHeight))
        requestRender()
    }

    fun release() {
        renderer.clearPending()
        onPause()
    }
}

private class PortraitBlurRenderer : GLSurfaceView.Renderer {
    private val pending = AtomicReference<SegmentedFrame?>(null)
    private var program = 0
    private var cameraTexture = 0
    private var maskTexture = 0
    private var surfaceWidth = 1
    private var surfaceHeight = 1
    private var cameraWidth = 0
    private var cameraHeight = 0
    private var maskWidth = 0
    private var maskHeight = 0
    private var maskUploadBuffer: ByteBuffer? = null
    private lateinit var quadBuffer: java.nio.FloatBuffer
    private var positionLocation = -1
    private var texCoordLocation = -1
    private var cameraLocation = -1
    private var maskLocation = -1
    private var texelLocation = -1
    private var imageAspectLocation = -1
    private var viewAspectLocation = -1
    private var blurEnabledLocation = -1
    @Volatile private var blurEnabled = true

    fun setBlurEnabled(enabled: Boolean) {
        blurEnabled = enabled
    }

    fun submit(frame: SegmentedFrame) {
        pending.getAndSet(frame)?.bitmap?.recycle()
    }

    fun clearPending() {
        pending.getAndSet(null)?.bitmap?.recycle()
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES20.glClearColor(0f, 0f, 0f, 1f)
        program = createProgram(VERTEX_SHADER, FRAGMENT_SHADER)
        val textures = IntArray(2)
        GLES20.glGenTextures(2, textures, 0)
        cameraTexture = textures[0]
        maskTexture = textures[1]
        configureTexture(cameraTexture)
        configureTexture(maskTexture)

        // Resolve shader locations once, not on every camera frame.
        positionLocation = GLES20.glGetAttribLocation(program, "aPosition")
        texCoordLocation = GLES20.glGetAttribLocation(program, "aTexCoord")
        cameraLocation = GLES20.glGetUniformLocation(program, "uCamera")
        maskLocation = GLES20.glGetUniformLocation(program, "uMask")
        texelLocation = GLES20.glGetUniformLocation(program, "uTexel")
        imageAspectLocation = GLES20.glGetUniformLocation(program, "uImageAspect")
        viewAspectLocation = GLES20.glGetUniformLocation(program, "uViewAspect")
        blurEnabledLocation = GLES20.glGetUniformLocation(program, "uBlurEnabled")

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

        // A recreated EGL context has no valid texture storage.
        cameraWidth = 0
        cameraHeight = 0
        maskWidth = 0
        maskHeight = 0
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        surfaceWidth = width.coerceAtLeast(1)
        surfaceHeight = height.coerceAtLeast(1)
        GLES20.glViewport(0, 0, surfaceWidth, surfaceHeight)
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)
        val frame = pending.getAndSet(null) ?: return
        try {
            GLES20.glUseProgram(program)

            // Allocate texture storage only when dimensions change. For normal
            // frames update the existing texture instead of redefining it.
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, cameraTexture)
            if (frame.bitmap.width != cameraWidth || frame.bitmap.height != cameraHeight) {
                GLUtils.texImage2D(GLES20.GL_TEXTURE_2D, 0, frame.bitmap, 0)
                cameraWidth = frame.bitmap.width
                cameraHeight = frame.bitmap.height
            } else {
                GLUtils.texSubImage2D(GLES20.GL_TEXTURE_2D, 0, 0, 0, frame.bitmap)
            }

            GLES20.glActiveTexture(GLES20.GL_TEXTURE1)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, maskTexture)
            var uploadBuffer = maskUploadBuffer
            if (uploadBuffer == null || uploadBuffer.capacity() != frame.mask.size) {
                uploadBuffer = ByteBuffer.allocateDirect(frame.mask.size)
                    .order(ByteOrder.nativeOrder())
                maskUploadBuffer = uploadBuffer
            }
            uploadBuffer.clear()
            uploadBuffer.put(frame.mask)
            uploadBuffer.position(0)

            GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1)
            if (frame.maskWidth != maskWidth || frame.maskHeight != maskHeight) {
                GLES20.glTexImage2D(
                    GLES20.GL_TEXTURE_2D, 0, GLES20.GL_LUMINANCE,
                    frame.maskWidth, frame.maskHeight, 0,
                    GLES20.GL_LUMINANCE, GLES20.GL_UNSIGNED_BYTE, uploadBuffer
                )
                maskWidth = frame.maskWidth
                maskHeight = frame.maskHeight
            } else {
                GLES20.glTexSubImage2D(
                    GLES20.GL_TEXTURE_2D, 0, 0, 0,
                    frame.maskWidth, frame.maskHeight,
                    GLES20.GL_LUMINANCE, GLES20.GL_UNSIGNED_BYTE, uploadBuffer
                )
            }

            GLES20.glUniform1i(cameraLocation, 0)
            GLES20.glUniform1i(maskLocation, 1)
            GLES20.glUniform2f(
                texelLocation,
                1f / frame.bitmap.width,
                1f / frame.bitmap.height
            )
            GLES20.glUniform1f(
                imageAspectLocation,
                frame.bitmap.width.toFloat() / frame.bitmap.height
            )
            GLES20.glUniform1f(
                viewAspectLocation,
                surfaceWidth.toFloat() / surfaceHeight
            )
            GLES20.glUniform1f(blurEnabledLocation, if (blurEnabled) 1f else 0f)

            quadBuffer.position(0)
            GLES20.glEnableVertexAttribArray(positionLocation)
            GLES20.glVertexAttribPointer(positionLocation, 2, GLES20.GL_FLOAT, false, 16, quadBuffer)
            quadBuffer.position(2)
            GLES20.glEnableVertexAttribArray(texCoordLocation)
            GLES20.glVertexAttribPointer(texCoordLocation, 2, GLES20.GL_FLOAT, false, 16, quadBuffer)

            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
            GLES20.glDisableVertexAttribArray(positionLocation)
            GLES20.glDisableVertexAttribArray(texCoordLocation)
        } finally {
            frame.bitmap.recycle()
        }
    }

    private fun configureTexture(texture: Int) {
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texture)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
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
        private const val VERTEX_SHADER = """
            attribute vec2 aPosition;
            attribute vec2 aTexCoord;
            varying vec2 vTexCoord;
            void main() {
                gl_Position = vec4(aPosition, 0.0, 1.0);
                vTexCoord = aTexCoord;
            }
        """

        private const val FRAGMENT_SHADER = """
            precision highp float;
            varying vec2 vTexCoord;
            uniform sampler2D uCamera;
            uniform sampler2D uMask;
            uniform vec2 uTexel;
            uniform float uImageAspect;
            uniform float uViewAspect;
            uniform float uBlurEnabled;

            void main() {
                vec2 uv = vTexCoord;
                if (uImageAspect > uViewAspect) {
                    float visible = uViewAspect / uImageAspect;
                    uv.x = (uv.x - 0.5) * visible + 0.5;
                } else {
                    float visible = uImageAspect / uViewAspect;
                    uv.y = (uv.y - 0.5) * visible + 0.5;
                }

                vec4 sharp = texture2D(uCamera, uv);
                vec2 d = uTexel * 8.0;
                vec3 blur = sharp.rgb * 0.20;
                blur += texture2D(uCamera, uv + vec2( d.x, 0.0)).rgb * 0.10;
                blur += texture2D(uCamera, uv + vec2(-d.x, 0.0)).rgb * 0.10;
                blur += texture2D(uCamera, uv + vec2(0.0,  d.y)).rgb * 0.10;
                blur += texture2D(uCamera, uv + vec2(0.0, -d.y)).rgb * 0.10;
                blur += texture2D(uCamera, uv + vec2( d.x,  d.y)).rgb * 0.10;
                blur += texture2D(uCamera, uv + vec2(-d.x,  d.y)).rgb * 0.10;
                blur += texture2D(uCamera, uv + vec2( d.x, -d.y)).rgb * 0.10;
                blur += texture2D(uCamera, uv + vec2(-d.x, -d.y)).rgb * 0.10;

                float confidence = texture2D(uMask, uv).r;
                float foreground = smoothstep(0.30, 0.70, confidence);
                vec3 background = mix(sharp.rgb, blur, uBlurEnabled);
                gl_FragColor = vec4(mix(background, sharp.rgb, foreground), 1.0);
            }
        """
    }
}
