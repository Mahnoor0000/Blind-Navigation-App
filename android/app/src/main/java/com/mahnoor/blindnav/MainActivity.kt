package com.mahnoor.blindnav

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.os.VibrationEffect
import android.os.Vibrator
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import android.view.WindowManager
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import okhttp3.Call
import okhttp3.Callback
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : AppCompatActivity(), TextToSpeech.OnInitListener {

    companion object {
        private const val TAG = "BlindNav"
        private const val DETECT_EVERY_MS = 800L
        private const val CAPTION_GAP_MS = 6000L     // pause after a caption finishes, so BLIP leaves CPU for YOLO
        private const val ERROR_REPEAT_MS = 10000L   // don't say "cannot reach server" on every failed frame
        private const val MAX_SIDE = 640             // frames are resized before sending; YOLO runs at 640 anyway
        private const val JPEG_QUALITY = 75

        private const val UTT_HAZARD = "hazard"
        private const val UTT_CAPTION = "caption"
        private const val UTT_ASK_PROMPT = "ask_prompt"
        private const val UTT_ANSWER = "answer"
    }

    private lateinit var previewView: PreviewView
    private lateinit var startButton: Button
    private lateinit var askButton: Button
    private lateinit var serverInput: EditText
    private lateinit var statusText: TextView

    private lateinit var tts: TextToSpeech
    private var ttsReady = false
    private var speech: SpeechRecognizer? = null
    private lateinit var cameraExecutor: ExecutorService
    private var cameraProvider: ProcessCameraProvider? = null

    private val http = OkHttpClient.Builder()
        .connectTimeout(3, TimeUnit.SECONDS)
        .readTimeout(30, TimeUnit.SECONDS)   // captions took up to ~22 s when the laptop was busy
        .build()

    // These are touched from the camera thread and OkHttp threads.
    @Volatile private var running = false
    @Volatile private var serverUrl = ""
    @Volatile private var lastDetect = 0L
    @Volatile private var lastCaption = 0L
    @Volatile private var lastError = 0L
    // From the Ask tap until the answer has been spoken. Live warnings pause so they don't talk over it.
    @Volatile private var asking = false
    // Set once the question is recognised; the camera thread sends the next frame with it.
    @Volatile private var pendingQuestion: String? = null
    // Only one request of each kind in flight, so a slow server doesn't pile up requests.
    private val detectBusy = AtomicBoolean(false)
    private val captionBusy = AtomicBoolean(false)

    private val permissions =
        registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { result ->
            if (result[Manifest.permission.CAMERA] == true) startCamera()
            else setStatus("Camera permission is needed")
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        previewView = findViewById(R.id.previewView)
        startButton = findViewById(R.id.startButton)
        askButton = findViewById(R.id.askButton)
        serverInput = findViewById(R.id.serverInput)
        statusText = findViewById(R.id.statusText)

        // Remember the last server address; the laptop's IP changes between networks.
        serverInput.setText(
            getPreferences(Context.MODE_PRIVATE).getString("server", "http://192.168.43.100:8000")
        )

        cameraExecutor = Executors.newSingleThreadExecutor()
        tts = TextToSpeech(this, this)

        startButton.setOnClickListener {
            if (running) stopNavigation() else if (readServerUrl()) startNavigation()
        }
        askButton.setOnClickListener { startAsk() }

        // The camera stays on from launch: Ask needs it even when navigation is stopped.
        if (hasPermission(Manifest.permission.CAMERA)) startCamera()
        permissions.launch(arrayOf(Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO))
    }

    override fun onInit(status: Int) {
        if (status != TextToSpeech.SUCCESS) {
            setStatus("Text-to-speech not available on this phone")
            return
        }
        tts.language = Locale.US
        tts.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(id: String?) {}
            override fun onDone(id: String?) = utteranceEnded(id)
            override fun onStop(id: String?, interrupted: Boolean) = utteranceEnded(id)
            @Deprecated("Deprecated in Java")
            override fun onError(id: String?) = utteranceEnded(id)
        })
        ttsReady = true
    }

    private fun utteranceEnded(id: String?) {
        when (id) {
            // Start listening only after the prompt, otherwise the mic hears the phone talking.
            UTT_ASK_PROMPT -> runOnUiThread { listenForQuestion() }
            UTT_ANSWER -> asking = false
        }
    }

    private fun hasPermission(p: String) =
        ContextCompat.checkSelfPermission(this, p) == PackageManager.PERMISSION_GRANTED

    private fun readServerUrl(): Boolean {
        val url = serverInput.text.toString().trim().trimEnd('/')
        if (url.toHttpUrlOrNull() == null) {
            speak("Server address is not valid", hazard = true)
            setStatus("Invalid address. Example: http://192.168.43.100:8000")
            return false
        }
        serverUrl = url
        getPreferences(Context.MODE_PRIVATE).edit().putString("server", url).apply()
        return true
    }

    // ---------- live navigation ----------

    private fun startNavigation() {
        if (cameraProvider == null) {
            speak("Camera is not ready", hazard = true)
            return
        }
        running = true
        lastDetect = 0L
        lastCaption = 0L
        startButton.text = getString(R.string.stop)
        serverInput.isEnabled = false
        setStatus("Starting…")
        speak("Navigation started", hazard = true)
    }

    private fun stopNavigation() {
        running = false
        startButton.text = getString(R.string.start)
        serverInput.isEnabled = true
        setStatus("Stopped")
        speak("Navigation stopped", hazard = true)
    }

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            cameraProvider = provider

            val preview = Preview.Builder().build()
            preview.setSurfaceProvider(previewView.surfaceProvider)

            // KEEP_ONLY_LATEST drops frames while we're busy instead of queueing old ones.
            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
            analysis.setAnalyzer(cameraExecutor) { image -> analyze(image) }

            provider.unbindAll()
            provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
        }, ContextCompat.getMainExecutor(this))
    }

    private fun analyze(image: ImageProxy) {
        try {
            // A recognised question takes priority: the photo is taken right after the user speaks.
            val question = pendingQuestion
            if (question != null) {
                pendingQuestion = null
                postAsk(question, toJpeg(image))
                return
            }

            if (!running || asking) return
            val now = System.currentTimeMillis()
            val doDetect = now - lastDetect >= DETECT_EVERY_MS && !detectBusy.get()
            val doCaption = now - lastCaption >= CAPTION_GAP_MS && !captionBusy.get()
            if (!doDetect && !doCaption) return

            val jpeg = toJpeg(image)
            if (doDetect) {
                lastDetect = now
                detectBusy.set(true)
                post("/detect", jpeg, detectBusy) { onDetect(it) }
            }
            if (doCaption) {
                captionBusy.set(true)
                post("/caption", jpeg, captionBusy) { onCaption(it) }
            }
        } catch (e: Exception) {
            Log.e(TAG, "frame failed", e)
        } finally {
            image.close()   // must always close, or CameraX stops sending frames
        }
    }

    private fun toJpeg(image: ImageProxy): ByteArray {
        val bmp = image.toBitmap()
        // Camera frames come in sideways; rotate so the server sees the scene upright.
        val scale = MAX_SIDE.toFloat() / maxOf(bmp.width, bmp.height)
        val m = Matrix().apply {
            postRotate(image.imageInfo.rotationDegrees.toFloat())
            if (scale < 1f) postScale(scale, scale)
        }
        val upright = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
        val out = ByteArrayOutputStream()
        upright.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, out)
        return out.toByteArray()
    }

    private fun imagePart(jpeg: ByteArray) = MultipartBody.Builder()
        .setType(MultipartBody.FORM)
        .addFormDataPart("image", "frame.jpg", jpeg.toRequestBody("image/jpeg".toMediaType()))

    private fun post(path: String, jpeg: ByteArray, busy: AtomicBoolean, onResult: (JSONObject) -> Unit) {
        val request = Request.Builder().url(serverUrl + path).post(imagePart(jpeg).build()).build()
        val isCaption = path == "/caption"
        fun finished() {
            busy.set(false)
            if (isCaption) lastCaption = System.currentTimeMillis()   // gap counts from when it finished
        }

        http.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                finished()
                Log.w(TAG, "$path failed: ${e.message}")
                // A slow caption isn't worth alarming the user; failed detections are.
                if (!isCaption) serverUnreachable()
            }

            override fun onResponse(call: Call, response: Response) {
                response.use {
                    finished()
                    if (!it.isSuccessful) {
                        Log.w(TAG, "$path returned HTTP ${it.code}")
                        return
                    }
                    try {
                        onResult(JSONObject(it.body!!.string()))
                    } catch (e: Exception) {
                        Log.e(TAG, "bad response from $path", e)
                    }
                }
            }
        })
    }

    private fun onDetect(json: JSONObject) {
        if (!running || asking) return
        if (!json.isNull("speak")) {
            val text = json.getString("speak")
            speak(text, hazard = true)
            vibrate()
            setStatus("⚠ $text")
        } else {
            setStatus("Scanning… (${json.optInt("total_ms")} ms)")
        }
    }

    private fun onCaption(json: JSONObject) {
        if (!running || asking) return
        val caption = json.optString("caption")
        if (caption.isNotBlank()) speak(caption, hazard = false)
    }

    // ---------- ask a question ----------

    private fun startAsk() {
        if (asking) return
        if (!readServerUrl()) return
        if (cameraProvider == null) {
            speak("Camera is not ready", hazard = true)
            return
        }
        if (!hasPermission(Manifest.permission.RECORD_AUDIO)) {
            permissions.launch(arrayOf(Manifest.permission.RECORD_AUDIO))
            return
        }
        if (!SpeechRecognizer.isRecognitionAvailable(this)) {
            speak("Speech recognition is not available on this phone", hazard = true)
            return
        }
        asking = true
        setStatus("Listening…")
        if (ttsReady) tts.speak("Ask your question", TextToSpeech.QUEUE_FLUSH, null, UTT_ASK_PROMPT)
        else listenForQuestion()
    }

    private fun listenForQuestion() {
        val recognizer = speech ?: SpeechRecognizer.createSpeechRecognizer(this).also { speech = it }
        recognizer.setRecognitionListener(object : RecognitionListener {
            override fun onResults(results: Bundle?) {
                val text = results
                    ?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                    ?.firstOrNull()
                if (text.isNullOrBlank()) {
                    askFailed("Sorry, I didn't catch that")
                } else {
                    setStatus("Q: $text\nThinking…")
                    pendingQuestion = text
                }
            }

            override fun onError(error: Int) {
                Log.w(TAG, "speech error $error")
                askFailed("Sorry, I didn't catch that")
            }

            override fun onReadyForSpeech(params: Bundle?) {}
            override fun onBeginningOfSpeech() {}
            override fun onRmsChanged(rmsdB: Float) {}
            override fun onBufferReceived(buffer: ByteArray?) {}
            override fun onEndOfSpeech() {}
            override fun onPartialResults(partialResults: Bundle?) {}
            override fun onEvent(eventType: Int, params: Bundle?) {}
        })
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, "en-US")
        }
        recognizer.startListening(intent)
    }

    private fun postAsk(question: String, jpeg: ByteArray) {
        val body = imagePart(jpeg).addFormDataPart("question", question).build()
        val request = Request.Builder().url("$serverUrl/ask").post(body).build()

        http.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                Log.w(TAG, "/ask failed: ${e.message}")
                askFailed("Could not get an answer from the server")
            }

            override fun onResponse(call: Call, response: Response) {
                response.use {
                    val answer = try {
                        if (it.isSuccessful) JSONObject(it.body!!.string()).optString("answer") else ""
                    } catch (e: Exception) {
                        ""
                    }
                    if (answer.isBlank()) {
                        askFailed("Could not get an answer from the server")
                        return
                    }
                    setStatus("Q: $question\nA: $answer")
                    if (ttsReady) tts.speak(answer, TextToSpeech.QUEUE_FLUSH, null, UTT_ANSWER)
                    else asking = false
                }
            }
        })
    }

    private fun askFailed(message: String) {
        asking = false
        speak(message, hazard = true)
        setStatus(message)
    }

    // ---------- shared ----------

    // Hazards interrupt whatever is being said; captions only play when nothing else is.
    private fun speak(text: String, hazard: Boolean) {
        if (!ttsReady) return
        if (hazard) {
            tts.speak(text, TextToSpeech.QUEUE_FLUSH, null, UTT_HAZARD)
        } else if (!tts.isSpeaking) {
            tts.speak(text, TextToSpeech.QUEUE_ADD, null, UTT_CAPTION)
        }
    }

    private fun serverUnreachable() {
        val now = System.currentTimeMillis()
        if (running && now - lastError > ERROR_REPEAT_MS) {
            lastError = now
            speak("Cannot reach the server", hazard = true)
            setStatus("Server not reachable: $serverUrl")
        }
    }

    private fun vibrate() {
        val v = getSystemService(Vibrator::class.java) ?: return
        v.vibrate(VibrationEffect.createOneShot(150, VibrationEffect.DEFAULT_AMPLITUDE))
    }

    private fun setStatus(text: String) = runOnUiThread { statusText.text = text }

    override fun onDestroy() {
        running = false
        speech?.destroy()
        cameraExecutor.shutdown()
        tts.shutdown()
        super.onDestroy()
    }
}