using Microsoft.CognitiveServices.Speech;
using System;
using System.Threading.Tasks;
using UnityEngine;
using UnityEngine.Networking;
using System.Collections;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Text.RegularExpressions;
/// <summary>
/// Handles real-time Arabic speech recognition using Azure Cognitive Services.
/// Manages microphone input, connection state, error recovery, and display output.
/// </summary>
public class ImamSTT : MonoBehaviour
{

    [Header("Azure Configuration")]
    public string subscriptionKey = "YOUR_KEY";
    public string region = "YOUR_REGION";

    [Header("Supabase Realtime Broadcast")]
    public string supabaseUrl = "https://oiffeqmclxydfohpsgmj.supabase.co";
    public string apiKey = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6Im9pZmZlcW1jbHh5ZGZvaHBzZ21qIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NzMyOTQ4NzIsImV4cCI6MjA4ODg3MDg3Mn0.1fz6UL7CQmse1F2HcIAhXdKoimxMBvwBOuxH6uxjWrg";
    public string mosqueId = "mosque1";

    [Header("Display Component")]
    public ArabicDisplay arabicDisplay;

    [Header("State Management")]
    public PrayerStateManager stateManager;

    [Header("Realtime WebSocket Sender")]
    public ImamRealtimeBroadcaster realtimeBroadcaster;

    [Header("Python Quran Text Matching")]
    public string pythonMatchUrl =
    "https://lahdat-noor-team-lahdat-noor-quran-server.hf.space/match-text";

    public string pythonResetUrl =
        "https://lahdat-noor-team-lahdat-noor-quran-server.hf.space/reset-session";

    private string NormalizePrayerCommand(
    string text
)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return "";
        }

        string normalized =
            text.Trim()
                .Replace("أ", "ا")
                .Replace("إ", "ا")
                .Replace("آ", "ا")
                .Replace("ٱ", "ا");

        normalized = Regex.Replace(
            normalized,
            @"[\u064B-\u065F\u0670]",
            ""
        );

        normalized = Regex.Replace(
            normalized,
            @"[^\u0600-\u06FF\s]",
            " "
        );

        normalized = Regex.Replace(
            normalized,
            @"\s+",
            " "
        ).Trim();

        return normalized;
    }

    private IEnumerator ResetPythonSession()
    {
        using (UnityWebRequest request =
            UnityWebRequest.PostWwwForm(
                pythonResetUrl,
                ""
            ))
        {
            yield return request.SendWebRequest();

            if (
                request.result ==
                UnityWebRequest.Result.Success
            )
            {
                Debug.Log(
                    "Python Quran session reset successfully."
                );
            }
            else
            {
                Debug.LogError(
                    "Python reset error: " +
                    request.error
                );
            }
        }
    }

    private SpeechRecognizer recognizer;
    private bool isListening = false;
    private bool isInitializing = false;
    private string partialText = "";
    private string recognizedText = "";
    private string lastPartialText = "";
    private string errorMessage = "";
    private bool wasErrorActive = false; // لمتابعة حالة الخطأ لضمان استمرار ظهورها
    private readonly ConcurrentQueue<string> pythonTextQueue =
    new ConcurrentQueue<string>();

    // يمنع تشغيل أكثر من طلب Python في نفس الوقت
    private bool isProcessingPythonQueue = false;
    // هل يوجد طلب لتصفير Python عند بداية ركعة جديدة؟
    private bool pythonResetRequested = false;

    // يمنع تشغيل أكثر من Reset في نفس الوقت
    private bool isResettingPythonSession = false;

    // يميز نتائج الركعة الحالية عن النتائج القديمة
    private int pythonSessionGeneration = 0;

    [Header("Quran Ordered Display")]
    [Tooltip("أقصى عدد كلمات تظهر في الشاشة الواحدة")]
    [SerializeField] private int maxWordsPerQuranPage = 12;

    [Tooltip("مدة القراءة التقريبية لكل كلمة")]
    [SerializeField] private float secondsPerQuranWord = 0.35f;

    [Tooltip("أقل مدة تبقى فيها صفحة القرآن")]
    [SerializeField] private float minimumQuranPageSeconds = 1.5f;

    [Tooltip("أقصى مدة تبقى فيها صفحة القرآن")]
    [SerializeField] private float maximumQuranPageSeconds = 4f;
    public string CurrentPartialText => partialText;

    [Serializable]
    private class PythonMatchMessage
    {
        public string mode;
        public int surah;
        public int ayah;
        public string text;
        public string decision;
        public string safety;
        public float score;
        public string transcription;
    }

    [Serializable]
    private class PythonMatchResponse
    {
        public bool success;
        public string received_text;
        public PythonMatchMessage result;
        public PythonMatchMessage[] messages;
    }
    private void InitializeRecognizer()

    {






        try
        {
            // 1. Initialize Speech Configuration with Azure Credentials
            var config = SpeechConfig.FromSubscription(subscriptionKey, region);
            config.SpeechRecognitionLanguage = "ar-SA";

            // 2. Configure Silence Timeouts to Handle Imam's Recitation Pauses
            // These settings prevent the recognizer from terminating the session during natural pauses
            config.SetProperty(PropertyId.SpeechServiceConnection_InitialSilenceTimeoutMs, "15000");
            config.SetProperty(PropertyId.SpeechServiceConnection_EndSilenceTimeoutMs, "1500");
            config.SetProperty(PropertyId.Speech_SegmentationSilenceTimeoutMs, "1500");

            // Wait 3 seconds of end silence before finalizing a result
            // This helps capture complete Quranic verses without premature cutoff
            config.SetProperty(
                PropertyId.SpeechServiceConnection_EndSilenceTimeoutMs,
                "500"
            );

            config.SetProperty(
                PropertyId.Speech_SegmentationSilenceTimeoutMs,
                "500"
            );

            // Initialize the recognizer with the specified configuration
            recognizer = new SpeechRecognizer(config);

            // 3. Enhance Accuracy using Phrase List Grammar
            // Injecting Quranic vocabulary and common prayer phrases to reduce STT hallucinations
            var phraseList = PhraseListGrammar.FromRecognizer(recognizer);
            phraseList.AddPhrase("الله أكبر");
            phraseList.AddPhrase("استووا");
            phraseList.AddPhrase("استقيموا");
            phraseList.AddPhrase("اعتدلوا");
            phraseList.AddPhrase("بسم الله الرحمن الرحيم");
            phraseList.AddPhrase("الحمد لله رب العالمين");
            phraseList.AddPhrase("الرحمن الرحيم");
            phraseList.AddPhrase("مالك يوم الدين");
            phraseList.AddPhrase("إياك نعبد وإياك نستعين");
            phraseList.AddPhrase("اهدنا الصراط المستقيم");
            phraseList.AddPhrase("صراط الذين أنعمت عليهم");
            phraseList.AddPhrase("غير المغضوب عليهم ولا الضالين");
            phraseList.AddPhrase("آمين");
            phraseList.AddPhrase("سمع الله لمن حمده");
            phraseList.AddPhrase("ربنا ولك الحمد");
            phraseList.AddPhrase("السلام عليكم ورحمة الله");
            string[] quranOpeningPhrases =
 {
    "الم",
    "ألف لام ميم",
    "الف لام ميم",

    "المص",
    "ألف لام ميم صاد",
    "الف لام ميم صاد",

    "الر",
    "ألف لام راء",
    "الف لام راء",

    "المر",
    "ألف لام ميم راء",
    "الف لام ميم راء",

    "كهيعص",
    "كاف هاء ياء عين صاد",

    "طه",
    "طا ها",
    "طاء هاء",

    "طسم",
    "طا سين ميم",
    "طاء سين ميم",

    "طس",
    "طا سين",
    "طاء سين",

    "يس",
    "يا سين",
    "ياسين",

    "ص",
    "صاد",

    "حم",
    "حا ميم",
    "حاء ميم",

    "حم عسق",
    "حا ميم عين سين قاف",
    "حاء ميم عين سين قاف",
    "عسق",
    "عين سين قاف",

    "ق",
    "قاف",

    "ن",
    "نون"
};

            foreach (
                string openingPhrase
                in quranOpeningPhrases
            )
            {
                phraseList.AddPhrase(
                    openingPhrase
                );
            }
            phraseList.AddPhrase("ذلك الكتاب لا ريب فيه هدى للمتقين");
            phraseList.AddPhrase("قل هو الله أحد");
            phraseList.AddPhrase("قل أعوذ برب الفلق");
            phraseList.AddPhrase("قل أعوذ برب الناس");




            // 4. Handle Partial/Ongoing Speech (Low Latency Detection)
            recognizer.Recognizing += (s, e) =>
            {
                partialText = e.Result.Text;

                // Triggered continuously as the Imam speaks (before the sentence ends)
                if (e.Result.Reason == ResultReason.RecognizingSpeech)
                {
                    string liveCleanText = PrayerTextNormalizer.Clean(e.Result.Text);

                    if (stateManager != null && !string.IsNullOrEmpty(liveCleanText))
                    {
                        // التعديل: نمرر false لأنها قيد النطق (Recognizing)
                        // Pass partial text immediately for flexible block matching (isFinal: false)
                        stateManager.ProcessImamSpeech(liveCleanText, false);
                    }
                }
            };

            // 5. Handle Finalized Speech (High Accuracy Detection)
            recognizer.Recognized += (s, e) =>
            {
                // Triggered only when Azure detects a full pause or the end of a sentence
                if (e.Result.Reason == ResultReason.RecognizedSpeech)
                {
                    string rawText = e.Result.Text;
                    string cleanText = PrayerTextNormalizer.Clean(rawText);

                    Debug.Log("Final Recognized Text: " + cleanText);
                    partialText = "";

                    if (!string.IsNullOrEmpty(cleanText))
                    {

                        // إرسال النص النهائي الذي تعرف عليه Azure إلى Python
                        // Python سيطابق النص مع قاعدة بيانات القرآن بدون معالجة الصوت

                        if (stateManager != null)
                        {
                            // نمرر true لأن هذا النص نهائي من Azure
                            // Pass finalized text to confirm or correct the prayer state
                            stateManager.ProcessImamSpeech(cleanText, true);
                        }

                        // حدث Azure قد يعمل خارج الـUnity main thread
                        // لذلك نضع النص في طابور، وسيتم إرساله من Update
                        // نرسل إلى Python فقط أثناء تلاوة القرآن
                        // ولا نرسل التكبيرات أو عبارات الصلاة الأخرى
                        // عبارات الصلاة ممنوع إرسالها إلى Python
                        // حتى لا يطابقها على آية قرآنية بالخطأ
                        string normalizedCommandText =
    NormalizePrayerCommand(cleanText);

                        bool isPrayerCommand =
                            normalizedCommandText == "الله اكبر" ||
                            normalizedCommandText.StartsWith(
                                "سمع الله لمن حمده"
                            ) ||
                            normalizedCommandText.StartsWith(
                                "ربنا ولك الحمد"
                            ) ||
                            normalizedCommandText.StartsWith(
                                "السلام عليكم"
                            ) ||
                            normalizedCommandText == "استووا" ||
                            normalizedCommandText == "استقيموا" ||
                            normalizedCommandText == "اعتدلوا" ||
                            normalizedCommandText == "امين";

                        if (
     stateManager != null &&
     (
         stateManager.CurrentState ==
             PrayerStateManager.PrayerState.STANDING_RECITATION ||
         stateManager.WaitingForNextRakahOrSalam
     ) &&
     !isPrayerCommand
 )
                        {
                            pythonTextQueue.Enqueue(cleanText);
                        }
                        else if (isPrayerCommand)
                        {
                            Debug.Log(
                                "Prayer command blocked from Python: " +
                                cleanText
                            );
                        }

                    }
                }
                else if (e.Result.Reason == ResultReason.NoMatch)
                {
                    // Handle cases where audio was detected but not recognized as valid speech
                    Debug.LogWarning("NOMATCH: Speech could not be recognized.");
                }
            };


            recognizer.Canceled += (s, e) =>
            {
                isListening = false;
                if (e.Reason == CancellationReason.Error)
                {
                    Debug.LogError($"Recognition canceled due to error: {e.ErrorDetails}");
                    // إبلاغ المصلي
                    string azureError = "{\"action\":\"SHOW_INFO\", \"text\":\"<color=yellow>⚠️ تنبيه: توقفت خدمة التعرف على الصوت مؤقتاً</color>\", \"currentState\":\"ERROR\"}";
                    SendToRealtimeBroadcast(azureError);
                }
            };
















            recognizer.SessionStopped += (s, e) =>
            {
                Debug.Log("Recognition session stopped.");
                isListening = false;
            };
        }
        catch (Exception ex)
        {
            Debug.LogError($"Failed to initialize Azure: {ex.Message}");
        }
    }

    public async void StartListening()
    {
        if (isInitializing) return;
        isInitializing = true;
        StartCoroutine(ResetPythonSession());

        // --- تعديلك المطلوب: فحص الإنترنت عند البداية ---
        if (Application.internetReachability == NetworkReachability.NotReachable)
        {
            string errorJson = "{\"action\":\"SHOW_INFO\", \"text\":\"<color=red>فشل الاتصال: تأكد من شبكة الإمام</color>\", \"currentState\":\"ERROR\"}";
            SendToRealtimeBroadcast(errorJson);
            isInitializing = false;
            return;
        }

        // --- تعديلك المطلوب: فحص المايكروفون عند البداية ---
        if (Microphone.devices.Length == 0)
        {
            string micErrorJson = "{\"action\":\"SHOW_INFO\", \"text\":\"<color=red>خطأ: ميكروفون الإمام غير متصل</color>\", \"currentState\":\"ERROR\"}";
            SendToRealtimeBroadcast(micErrorJson);
            isInitializing = false;
            return;
        }

        if (recognizer != null) { try { recognizer.Dispose(); } catch { } recognizer = null; }

        InitializeRecognizer();

        if (recognizer != null)
        {
            try
            {
                await recognizer.StartContinuousRecognitionAsync();
                isListening = true;
                Debug.Log("Listening started successfully.");
            }
            catch (Exception ex)
            {
                Debug.LogError($"Failed to start: {ex.Message}");
            }
        }
        isInitializing = false;
    }

    public async Task StopListeningAsync()
    {
        errorMessage = "";
        if (isListening && recognizer != null)
        {
            await recognizer.StopContinuousRecognitionAsync();
            isListening = false;
            Debug.Log("Listening stopped successfully.");
        }
    }

    void Update()
    {
        // تشغيل مسار Python واحد فقط حتى لا تتداخل
        // طلبات القرآن أو تظهر الآيات بترتيب خاطئ
        // عند بداية ركعة جديدة، Reset له الأولوية
        if (
            pythonResetRequested &&
            !isProcessingPythonQueue &&
            !isResettingPythonSession
        )
        {
            StartCoroutine(
                PerformRequestedPythonReset()
            );
        }

        // لا نرسل قراءة الركعة الجديدة
        // إلا بعد انتهاء Reset
        else if (
            !pythonResetRequested &&
            !isResettingPythonSession &&
            !isProcessingPythonQueue &&
            !pythonTextQueue.IsEmpty
        )
        {
            StartCoroutine(
                ProcessPythonQueue()
            );
        }
        if (!Application.isEditor)
        {
            bool isNetAvailable = Application.internetReachability != NetworkReachability.NotReachable;
            bool isMicAvailable = Microphone.devices.Length > 0;

            if (isListening)
            {
                if (!isMicAvailable || !isNetAvailable)
                {
                    wasErrorActive = true;
                    if (!isMicAvailable)
                    {
                        string micError = "{\"action\":\"SHOW_INFO\", \"text\":\"<color=red>⚠️ تنبيه: تم فصل ميكروفون الإمام</color>\", \"currentState\":\"ERROR\"}";
                        SendToRealtimeBroadcast(micError);
                    }
                    if (!isNetAvailable)
                    {
                        string netError = "{\"action\":\"SHOW_INFO\", \"text\":\"<color=red>⚠️ تنبيه: انقطع اتصال الإمام بالشبكة</color>\", \"currentState\":\"ERROR\"}";
                        SendToRealtimeBroadcast(netError);
                    }
                }
                else if (wasErrorActive)
                {
                    // مسح الرسالة فور عودة الاتصال
                    wasErrorActive = false;
                    string clearMsg = "{\"action\":\"CLEAR_SCREEN\", \"text\":\"\", \"currentState\":\"NORMAL\"}";
                    SendToRealtimeBroadcast(clearMsg);
                }
            }
        }
    }

    async void OnDestroy()
    {
        if (recognizer != null)
        {
            try
            {
                if (isListening) await recognizer.StopContinuousRecognitionAsync();
                recognizer.Dispose();
                Debug.Log("Recognizer disposed.");
            }
            catch { }
        }
    }

    public async void StopListening()
    {
        errorMessage = "";

        if (isListening && recognizer != null)
        {
            await recognizer.StopContinuousRecognitionAsync();
            isListening = false;
            Debug.Log("STT Stopped.");
        }
        else
        {
            Debug.LogWarning("StopListening called but recognizer was not active.");
        }
    }
    public void SendToRealtimeBroadcast(string jsonOutput)
    {
        if (realtimeBroadcaster != null)
        {
            // هذا السطر يرسل الـ packet الجاهز إلى سكربت البث الفعلي.

            realtimeBroadcaster.BroadcastPrayerPacket(jsonOutput);
            Debug.Log("Prayer packet sent from ImamSTT");
        }
        else
        {
            // يظهر هذا الخطأ إذا ما تم ربط Realtime Broadcaster في الـ Inspector.

            Debug.LogError("Realtime Broadcaster is not assigned in ImamSTT");
        }
    }
    [Serializable]
    private class TextMatchRequest
    {
        public string text;
    }

    public void RequestPythonResetForNewRakah()
    {
        // أي رد قديم من الركعة السابقة يصبح غير صالح
        pythonSessionGeneration++;

        // حذف نصوص Azure القديمة التي لم تُرسل إلى Python
        while (
            pythonTextQueue.TryDequeue(
                out string ignoredText
            )
        )
        {
        }

        pythonResetRequested = true;

        Debug.Log(
            "Python reset requested for new Rakah. " +
            "Generation: " +
            pythonSessionGeneration
        );
    }
    private IEnumerator PerformRequestedPythonReset()
    {
        if (isResettingPythonSession)
        {
            yield break;
        }

        isResettingPythonSession = true;

        int resetGeneration =
            pythonSessionGeneration;

        yield return StartCoroutine(
            ResetPythonSession()
        );

        // إذا ما جاء طلب أحدث أثناء تنفيذ Reset
        if (
            resetGeneration ==
            pythonSessionGeneration
        )
        {
            pythonResetRequested = false;
        }

        isResettingPythonSession = false;

        Debug.Log(
            "Python reset completed for Rakah. " +
            "Generation: " +
            resetGeneration
        );
    }

    private IEnumerator ProcessPythonQueue()
    {
        if (isProcessingPythonQueue)
        {
            yield break;
        }

        isProcessingPythonQueue = true;

        int requestGeneration =
            pythonSessionGeneration;

        while (
            !pythonResetRequested &&
            requestGeneration ==
                pythonSessionGeneration &&
            pythonTextQueue.TryDequeue(
                out string textToSend
            )
        )
        {
            Debug.Log(
                "Sending Azure text to Python: " +
                textToSend
            );

            yield return StartCoroutine(
                SendTextToPython(
                    textToSend,
                    requestGeneration
                )
            );
        }

        isProcessingPythonQueue = false;
    }


    private List<string> BuildOrderedQuranPages(
        PythonMatchMessage[] messages
    )
    {
        List<string> pages = new List<string>();

        if (messages == null)
        {
            return pages;
        }

        int safeMaxWords = Mathf.Max(
            1,
            maxWordsPerQuranPage
        );

        string currentPage = "";
        int currentPageWordCount = 0;

        foreach (PythonMatchMessage message in messages)
        {
            if (
                message == null ||
                message.safety != "SAFE_TO_DISPLAY" ||
                string.IsNullOrWhiteSpace(message.text)
            )
            {
                continue;
            }

            string[] words = message.text.Split(
                new char[] { ' ' },
                StringSplitOptions.RemoveEmptyEntries
            );

            int currentWordIndex = 0;

            while (currentWordIndex < words.Length)
            {
                int remainingSpace =
                    safeMaxWords -
                    currentPageWordCount;

                // الصفحة الحالية امتلأت
                if (remainingSpace <= 0)
                {
                    if (
                        !string.IsNullOrWhiteSpace(
                            currentPage
                        )
                    )
                    {
                        pages.Add(currentPage);
                    }

                    currentPage = "";
                    currentPageWordCount = 0;
                    remainingSpace = safeMaxWords;
                }

                int wordsToTake = Mathf.Min(
                    remainingSpace,
                    words.Length - currentWordIndex
                );

                string pagePart = string.Join(
                    " ",
                    words,
                    currentWordIndex,
                    wordsToTake
                );

                if (
                    string.IsNullOrWhiteSpace(
                        currentPage
                    )
                )
                {
                    currentPage = pagePart;
                }
                else
                {
                    // نفصل الآيات أو أجزاء النص بسطر
                    currentPage += " " + pagePart;
                }

                currentPageWordCount += wordsToTake;
                currentWordIndex += wordsToTake;

                if (
                    currentPageWordCount >=
                    safeMaxWords
                )
                {
                    pages.Add(currentPage);

                    currentPage = "";
                    currentPageWordCount = 0;
                }
            }
        }

        if (!string.IsNullOrWhiteSpace(currentPage))
        {
            pages.Add(currentPage);
        }

        return pages;
    }


    private float GetQuranPageDisplaySeconds(
        string pageText
    )
    {
        if (string.IsNullOrWhiteSpace(pageText))
        {
            return minimumQuranPageSeconds;
        }

        string[] words = pageText.Split(
            new char[] { ' ', '\n' },
            StringSplitOptions.RemoveEmptyEntries
        );

        float calculatedSeconds =
            words.Length *
            secondsPerQuranWord;

        return Mathf.Clamp(
            calculatedSeconds,
            minimumQuranPageSeconds,
            maximumQuranPageSeconds
        );
    }


    private IEnumerator SendTextToPython(string text, int requestGeneration)
    {
        TextMatchRequest requestData = new TextMatchRequest
        {
            text = text
        };

        string json = JsonUtility.ToJson(requestData);
        byte[] bodyRaw = System.Text.Encoding.UTF8.GetBytes(json);

        using (UnityWebRequest request = new UnityWebRequest(
            pythonMatchUrl,
            UnityWebRequest.kHttpVerbPOST
        ))
        {
            request.uploadHandler = new UploadHandlerRaw(bodyRaw);
            request.downloadHandler = new DownloadHandlerBuffer();

            request.SetRequestHeader(
                "Content-Type",
                "application/json; charset=utf-8"
            );

            yield return request.SendWebRequest();
            // لو بدأت ركعة جديدة أثناء انتظار الرد، نتجاهل الرد القديم
            if (
                requestGeneration !=
                    pythonSessionGeneration ||
                pythonResetRequested
            )
            {
                yield break;
            }

            if (request.result == UnityWebRequest.Result.Success)
            {
                string responseJson =
                    request.downloadHandler.text;

                Debug.Log(
                    "Python Match Response: " +
                    responseJson
                );

                PythonMatchResponse pythonResponse =
                    JsonUtility.FromJson<PythonMatchResponse>(
                        responseJson
                    );

                if (
                    pythonResponse != null &&
                    pythonResponse.success &&
                    pythonResponse.messages != null
                )
                {
                    List<string> orderedPages =
                        BuildOrderedQuranPages(
                            pythonResponse.messages
                        );

                    foreach (string pageText in orderedPages)
                    {
                        if (
    requestGeneration !=
        pythonSessionGeneration ||
    pythonResetRequested
)
                        {
                            yield break;
                        }
                        if (stateManager != null)
                        {
                            stateManager.DisplayPythonQuranText(
                                pageText
                            );
                        }

                        float displaySeconds =
                            GetQuranPageDisplaySeconds(
                                pageText
                            );

                        Debug.Log(
                            "Quran page displayed for " +
                            displaySeconds +
                            " seconds: " +
                            pageText
                        );

                        yield return new WaitForSeconds(
                            displaySeconds
                        );
                    }
                }
                else
                {
                    Debug.LogWarning(
                        "Python response was empty " +
                        "or contained no messages."
                    );
                }
            }
            else
            {
                Debug.LogError(
                    "Python Match Error: " +
                    request.error
                );

                Debug.LogError(
                    request.downloadHandler.text
                );
            }
        }
    }
}