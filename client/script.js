// const startButton = document.getElementById('startButton'); // Remove this line
// const recordButton = document.getElementById('recordButton'); // Already removed
// const stopButton = document.getElementById('stopButton'); // <--- DELETE THIS LINE

if (stopButton) { // This 'if' block might now be problematic if stopButton is defined later. Consider moving this logic too.
    stopButton.onclick = () => {
        if (mediaRecorder && mediaRecorder.state === 'recording') {
            mediaRecorder.stop();
            if(recordButton) recordButton.disabled = false; 
            if(startButton) startButton.disabled = false; 
            stopButton.disabled = true;
            statusDiv.textContent = 'Recording stopped. Processing...';
            appendMessageToChatLog("[Recording stopped]", 'user');
        }
    };
} else {
    console.warn("Element with ID 'stopButton' not found. 'onclick' handler not attached.");
}
const audioPlayback = document.getElementById('audioPlayback');
const statusDiv = document.getElementById('status');
const audioFileInput = document.getElementById('audioFileInput');
const uploadButton = document.getElementById('uploadButton'); // Make sure this is declared
// const chatLog = document.getElementById('chatLog'); // <--- DELETE THIS LINE
const scrollToTopBtn = document.getElementById('scrollToTopBtn'); // Get the scroll to top button

let mediaRecorder;
let audioChunks = [];
let lastInputMethod = null; // Variable to store 'record' or 'upload'

// Function to append messages to the chat log
function appendMessageToChatLog(message, sender) {
    const messageDiv = document.createElement('div');
    messageDiv.classList.add('message');
    
    const timestampSpan = document.createElement('span');
    timestampSpan.classList.add('timestamp');
    const now = new Date();
    timestampSpan.textContent = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

    const senderStrong = document.createElement('strong');

    if (sender === 'user') {
        messageDiv.classList.add('user-message');
        senderStrong.textContent = 'You: ';
    } else if (sender === 'agent') {
        messageDiv.classList.add('agent-message');
        senderStrong.textContent = 'Agent: ';
    } else {
        senderStrong.textContent = 'System: ';
    }

    messageDiv.appendChild(senderStrong);
    messageDiv.append(message); 
    messageDiv.appendChild(timestampSpan); // Add timestamp to the message
    chatLog.appendChild(messageDiv);
    // chatLog.scrollTop = chatLog.scrollHeight; // Keep this if chatLog itself might scroll due to max-height or similar
    window.scrollTo(0, document.body.scrollHeight); // Scroll the entire window to the bottom
}

// ADD THIS FUNCTION DEFINITION HERE 
async function sendAudioDataToServer(audioData, fileName) { 
    statusDiv.textContent = 'Sending audio to server...';
    appendMessageToChatLog("[Sending audio for transcription...]", 'user');
    const formData = new FormData();
    // If fileName is not provided (e.g., for blobs from recording), give a default
    formData.append('audio_file', audioData, fileName || 'recording.webm'); 

    try {
        // 1. STT Call
        const sttResponseFetch = await fetch('http://127.0.0.1:8000/stt/', {
            method: 'POST',
            body: formData 
        });

        if (!sttResponseFetch.ok) {
            const errorData = await sttResponseFetch.json().catch(() => ({ detail: sttResponseFetch.statusText }));
            throw new Error(`STT Error: ${sttResponseFetch.status} - ${errorData.detail || sttResponseFetch.statusText}`);
        }
        const sttResult = await sttResponseFetch.json();
        appendMessageToChatLog(`Transcribed: "${sttResult.transcribed_text}"`, 'user');
        statusDiv.textContent = 'Transcription received. Understanding intent...';

        // 2. NLU Call
        const nluResponseFetch = await fetch('http://127.0.0.1:8000/nlu/', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: sttResult.transcribed_text })
        });

        if (!nluResponseFetch.ok) {
            const errorData = await nluResponseFetch.json().catch(() => ({ detail: nluResponseFetch.statusText }));
            throw new Error(`NLU Error: ${nluResponseFetch.status} - ${errorData.detail || nluResponseFetch.statusText}`);
        }
        const nluResult = await nluResponseFetch.json();
        appendMessageToChatLog(`Intent: ${nluResult.intent}`, 'system');
        statusDiv.textContent = 'Intent understood. Generating reply...';

        // 3. Reply Call
        const replyResponseFetch = await fetch('http://127.0.0.1:8000/reply/', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                intent: nluResult.intent,
                entities: nluResult.entities,
                user_text: nluResult.text 
            })
        });

        if (!replyResponseFetch.ok) {
            const errorData = await replyResponseFetch.json().catch(() => ({ detail: replyResponseFetch.statusText }));
            throw new Error(`Reply Error: ${replyResponseFetch.status} - ${errorData.detail || replyResponseFetch.statusText}`);
        }
        const replyResult = await replyResponseFetch.json();
        appendMessageToChatLog(replyResult.reply_text, 'agent');
        statusDiv.textContent = 'Reply received. Generating audio...';

        // 4. TTS Call
        const ttsResponseFetch = await fetch('http://127.0.0.1:8000/tts/', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: replyResult.reply_text })
        });

        if (!ttsResponseFetch.ok) {
            const errorData = await ttsResponseFetch.json().catch(() => ({ detail: ttsResponseFetch.statusText }));
            throw new Error(`TTS Error: ${ttsResponseFetch.status} - ${errorData.detail || ttsResponseFetch.statusText}`);
        }
        
        const ttsAudioBlob = await ttsResponseFetch.blob();
        const ttsAudioUrl = URL.createObjectURL(ttsAudioBlob);
        audioPlayback.src = ttsAudioUrl;
        audioPlayback.play();
        statusDiv.textContent = 'Agent response playing.';

        audioPlayback.onended = () => {
            statusDiv.textContent = 'Agent finished. Ready for your next input.';
            if (lastInputMethod === 'record') {
                if (recordButton && !recordButton.disabled) {
                    appendMessageToChatLog('[Auto-restarting recording...]', 'system');
                    recordButton.click();
                }
            } else if (lastInputMethod === 'upload') {
                // We can't directly re-open the file dialog for security reasons.
                // Instead, we can prompt the user or re-enable the upload button clearly.
                appendMessageToChatLog('[Please select a new file to upload.]', 'system');
                statusDiv.textContent = 'Please select a new audio file to continue.';
                if (audioFileInput) audioFileInput.value = ''; // Clear previous selection
                if (uploadButton) uploadButton.disabled = false;
                // Optionally, you could try audioFileInput.click() here, 
                // but browser support and behavior can be inconsistent for programmatic clicks on file inputs.
                // For a smoother experience, guiding the user to click is often more reliable.
            }
        };

    } catch (error) {
        console.error('Error in processing chain:', error);
        statusDiv.textContent = `Error: ${error.message}`;
        appendMessageToChatLog(`Error: ${error.message}`, 'system');
        // Ensure buttons are re-enabled on error too
        if (recordButton) recordButton.disabled = false;
        if (stopButton) stopButton.disabled = true;
        if (uploadButton) uploadButton.disabled = false;
    }
}

// Ensure the recordButton.onclick handler has the full recording logic
if (recordButton) {
    recordButton.onclick = async () => {
        lastInputMethod = 'record'; // Set last input method
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            mediaRecorder = new MediaRecorder(stream);

            mediaRecorder.ondataavailable = event => {
                audioChunks.push(event.data);
            };

            mediaRecorder.onstop = async () => {
                const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
                // audioPlayback.src = URL.createObjectURL(audioBlob); // Optionally play locally
                audioChunks = [];
                await sendAudioDataToServer(audioBlob, 'recorded_audio.webm'); 
            };

            mediaRecorder.start();
            recordButton.disabled = true;
            if(stopButton) stopButton.disabled = false;
            statusDiv.textContent = 'Recording...';
            appendMessageToChatLog("[Recording started]", 'user');
        } catch (error) {
            console.error('Error accessing microphone:', error);
            statusDiv.textContent = 'Error accessing microphone: ' + error.message;
            appendMessageToChatLog('Error accessing microphone: ' + error.message, 'system');
        }
    };
}

audioFileInput.onchange = async function(event) {
    const file = event.target.files[0];
    if (file) {
        lastInputMethod = 'upload'; // Set last input method
        statusDiv.textContent = 'Audio file selected. Processing...';
        appendMessageToChatLog(`[Selected audio file: ${file.name}]`, 'user');
        await sendAudioDataToServer(file); 
    }
};

// Optional: If you have a separate upload button functionality
if (uploadButton) { // Check if the button exists
    uploadButton.onclick = async () => {
        if (audioFileInput.files.length > 0) {
            lastInputMethod = 'upload'; // Set last input method
            const file = audioFileInput.files[0];
            statusDiv.textContent = 'Uploading audio file...';
            appendMessageToChatLog(`[Uploading audio file: ${file.name}]`, 'user');
            await sendAudioDataToServer(file);
        } else {
            statusDiv.textContent = 'Please select an audio file first.';
            appendMessageToChatLog('Please select an audio file first.', 'system');
        }
    };
}

// Scroll to Top Button Logic
if (scrollToTopBtn) {
    // When the user scrolls down 20px from the top of the document, show the button
    window.onscroll = function() {scrollFunction()};

    function scrollFunction() {
        if (document.body.scrollTop > 20 || document.documentElement.scrollTop > 20) {
            scrollToTopBtn.style.display = "block";
        } else {
            scrollToTopBtn.style.display = "none";
        }
    }

    // When the user clicks on the button, scroll to the top of the document
    scrollToTopBtn.onclick = function() {
        document.body.scrollTop = 0; // For Safari
        document.documentElement.scrollTop = 0; // For Chrome, Firefox, IE and Opera
    }
}

const callAgentButton = document.getElementById('callAgentButton');
const hangupButton = document.getElementById('hangupButton');
const callStatusDiv = document.getElementById('callStatus');
const nameInput = document.getElementById('nameInput');
const chatLog = document.getElementById('log'); 
const recordButton = document.getElementById('recordButton'); 
const stopButton = document.getElementById('stopButton');
const audioFileInput = document.getElementById('audioFileInput');
const uploadButton = document.getElementById('uploadButton');
const responseTextDiv = document.getElementById('responseText');
const responseAudio = document.getElementById('responseAudio');
const statusDiv = document.getElementById('status'); // For general recording/upload status

let twilioDevice;
let activeConnection;
let webSocket;
let audioContext;
let pcmPlayer;
let mediaRecorder;
let audioChunks = [];
let lastInputMethod = ''; // Or null, your choice for default

// DOM Elements - declare them preferably before DOMContentLoaded or at the start of it
const callAgentButton = document.getElementById('callAgentButton');
const hangupButton = document.getElementById('hangupButton');
const callStatusDiv = document.getElementById('callStatus'); // For Twilio call status
const nameInput = document.getElementById('nameInput');
const chatLog = document.getElementById('log'); 
const recordButton = document.getElementById('recordButton'); 
const stopButton = document.getElementById('stopButton');
const audioFileInput = document.getElementById('audioFileInput');
const uploadButton = document.getElementById('uploadButton');
const responseTextDiv = document.getElementById('responseText');
const responseAudio = document.getElementById('responseAudio');
const statusDiv = document.getElementById('status'); // For general recording/upload status
const audioPlayback = document.getElementById('audioPlayback');
const scrollToTopBtn = document.getElementById('scrollToTopBtn');

let twilioDevice;
let activeConnection;
let webSocket;
let audioContext;
let pcmPlayer;
let mediaRecorder;
let audioChunks = [];
let lastInputMethod = ''; // 'record', 'upload', or 'call'

async function initializeTwilioDevice() {
    appendMessageToChatLog('[Initializing Twilio Device...]', 'system');
    callStatusDiv.textContent = 'Initializing...';
    try {
        const response = await fetch('http://127.0.0.1:8000/token', { method: 'POST' }); // Ensure this matches your backend endpoint
        if (!response.ok) {
            const errorData = await response.json().catch(() => ({ detail: response.statusText }));
            throw new Error(`Failed to get Twilio token: ${errorData.detail || response.statusText}`);
        }
        const data = await response.json();
        const token = data.token;

        twilioDevice = new Twilio.Device(token, {
            logLevel: 1, // 0: silent, 1: error, 2: warn, 3: info, 4: debug, 5: trace
            // edge: "frankfurt", // Optional: specify an edge for latency optimization e.g. "ashburn", "dublin", "frankfurt", "singapore", "sydney", "tokyo", "sao-paulo"
        });

        twilioDevice.on("ready", function(device) {
            appendMessageToChatLog('[Twilio Device Ready]', 'system');
            callStatusDiv.textContent = 'Ready to call';
            callAgentButton.disabled = false;
        });

        twilioDevice.on("error", function(error) {
            console.error("Twilio.Device Error: ", error);
            appendMessageToChatLog(`[Twilio Error: ${error.message}]`, 'system');
            callStatusDiv.textContent = `Error: ${error.message}`;
            callAgentButton.disabled = true; // Or re-enable after a delay
        });

        twilioDevice.on("connect", function(connection) {
            activeConnection = connection;
            appendMessageToChatLog('[Call Connected]', 'system');
            callStatusDiv.textContent = 'Call Connected';
            callAgentButton.disabled = true;
            hangupButton.disabled = false;
            // At this point, the microphone is captured by Twilio and audio is being streamed.
            // You would need to handle how this audio stream is sent to your STT service.
            // Twilio has features like <Stream> in TwiML or Media Streams for server-side audio access.
            // For now, this example focuses on establishing the call.
        });

        twilioDevice.on("disconnect", function(connection) {
            activeConnection = null;
            appendMessageToChatLog('[Call Disconnected]', 'system');
            callStatusDiv.textContent = 'Call Disconnected. Ready for new call.';
            callAgentButton.disabled = false;
            hangupButton.disabled = true;
        });

        // Optional: Handle incoming calls if you configure incoming_allow=True in VoiceGrant
        // twilioDevice.on("incoming", function(connection) {
        //     appendMessageToChatLog(`[Incoming call from ${connection.parameters.From}]`, 'system');
        //     // activeConnection = connection;
        //     // connection.accept(); // or connection.reject();
        // });

        // Register the device. This will try to connect to Twilio's signaling servers.
        twilioDevice.register();

    } catch (error) {
        console.error('Error initializing Twilio Device:', error);
        appendMessageToChatLog(`[Error initializing Twilio: ${error.message}]`, 'system');
        callStatusDiv.textContent = `Initialization Error: ${error.message}`;
        if(callAgentButton) callAgentButton.disabled = true;
    }
}

if (callAgentButton) {
    callAgentButton.onclick = async () => {
        if (!twilioDevice) {
            appendMessageToChatLog('[Twilio Device not initialized. Please wait or refresh.]', 'system');
            return;
        }
        appendMessageToChatLog('[Attempting to call agent...]', 'system');
        callStatusDiv.textContent = 'Calling...';
        
        // To make a call to a TwiML Application (which then can Say, Dial another client/number, etc.)
        // The TwiML App's Voice URL will be invoked.
        // For client-to-client, the TwiML App might use <Dial><Client>another_client_identity</Client></Dial>
        // For calling a phone number, it might use <Dial>+1234567890</Dial>
        // For this example, we assume your TwiML App handles what to do next.
        // You can also pass parameters to your TwiML app if needed.
        const params = {}; // e.g. { To: "client_or_number_to_call_via_twiml" }
        
        try {
            // This initiates an outbound call using the TwiML App specified in the VoiceGrant on the server
            await twilioDevice.connect({ params }); 
        } catch (error) {
            console.error("Call failed: ", error);
            appendMessageToChatLog(`[Call failed: ${error.message}]`, 'system');
            callStatusDiv.textContent = `Call Error: ${error.message}`;
            callAgentButton.disabled = false;
        }
    };
}

if (hangupButton) {
    hangupButton.onclick = () => {
        if (twilioDevice) {
            twilioDevice.disconnectAll(); // Disconnects the active call
        }
    };
}

// Initialize Twilio Device when the script loads
// Ensure this is called after the Twilio SDK script is loaded in index.html
// window.onload = () => { // Or use DOMContentLoaded
// initializeTwilioDevice(); 
// };
// It's better to call initializeTwilioDevice after the DOM is fully loaded and elements are available.
// If your script is at the end of body, it might be fine, but DOMContentLoaded is safer.

document.addEventListener('DOMContentLoaded', () => {
    // Initialize other parts of your UI if needed
    // ... (your existing recordButton, stopButton, audioFileInput listeners)

    // Initialize Twilio
    initializeTwilioDevice();

    // Setup event listeners now that all elements are defined
    if (stopButton) {
        stopButton.onclick = () => {
            if (mediaRecorder && mediaRecorder.state === 'recording') {
                mediaRecorder.stop();
                if(recordButton) recordButton.disabled = false; 
                // if(startButton) startButton.disabled = false; // startButton seems removed
                stopButton.disabled = true;
                if(statusDiv) statusDiv.textContent = 'Recording stopped. Processing...';
                appendMessageToChatLog("[Recording stopped]", 'user');
            }
        };
    } else {
        console.warn("Element with ID 'stopButton' not found. 'onclick' handler not attached.");
    }

    if (recordButton) {
        recordButton.onclick = async () => {
            lastInputMethod = 'record'; // Set last input method
            try {
                const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
                mediaRecorder = new MediaRecorder(stream);

                mediaRecorder.ondataavailable = event => {
                    audioChunks.push(event.data);
                };

                mediaRecorder.onstop = async () => {
                    const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
                    // audioPlayback.src = URL.createObjectURL(audioBlob); // Optionally play locally
                    audioChunks = [];
                    await sendAudioDataToServer(audioBlob, 'recorded_audio.webm'); 
                };

                mediaRecorder.start();
                recordButton.disabled = true;
                if(stopButton) stopButton.disabled = false;
                statusDiv.textContent = 'Recording...';
                appendMessageToChatLog("[Recording started]", 'user');
            } catch (error) {
                console.error('Error accessing microphone:', error);
                statusDiv.textContent = 'Error accessing microphone: ' + error.message;
                appendMessageToChatLog('Error accessing microphone: ' + error.message, 'system');
            }
        };
    }

    if (audioFileInput) {
        audioFileInput.onchange = async function(event) {
            const file = event.target.files[0];
            if (file) {
                lastInputMethod = 'upload'; // Set last input method
                statusDiv.textContent = 'Audio file selected. Processing...';
                appendMessageToChatLog(`[Selected audio file: ${file.name}]`, 'user');
                await sendAudioDataToServer(file); 
            }
        };
    }

    if (uploadButton) {
        uploadButton.onclick = async () => {
            if (audioFileInput.files.length > 0) {
                lastInputMethod = 'upload'; // Set last input method
                const file = audioFileInput.files[0];
                statusDiv.textContent = 'Uploading audio file...';
                appendMessageToChatLog(`[Uploading audio file: ${file.name}]`, 'user');
                await sendAudioDataToServer(file);
            } else {
                statusDiv.textContent = 'Please select an audio file first.';
                appendMessageToChatLog('Please select an audio file first.', 'system');
            }
        };
    }

    if (scrollToTopBtn) {
        // When the user scrolls down 20px from the top of the document, show the button
        window.onscroll = function() {scrollFunction()};

        function scrollFunction() {
            if (document.body.scrollTop > 20 || document.documentElement.scrollTop > 20) {
                scrollToTopBtn.style.display = "block";
            } else {
                scrollToTopBtn.style.display = "none";
            }
        }

        // When the user clicks on the button, scroll to the top of the document
        scrollToTopBtn.onclick = function() {
            document.body.scrollTop = 0; // For Safari
            document.documentElement.scrollTop = 0; // For Chrome, Firefox, IE and Opera
        }
    }

    if (callAgentButton) {
        callAgentButton.onclick = async () => {
            if (!twilioDevice) {
                appendMessageToChatLog('[Twilio Device not initialized. Please wait or refresh.]', 'system');
                return;
            }
            appendMessageToChatLog('[Attempting to call agent...]', 'system');
            callStatusDiv.textContent = 'Calling...';
            
            // To make a call to a TwiML Application (which then can Say, Dial another client/number, etc.)
            // The TwiML App's Voice URL will be invoked.
            // For client-to-client, the TwiML App might use <Dial><Client>another_client_identity</Client></Dial>
            // For calling a phone number, it might use <Dial>+1234567890</Dial>
            // For this example, we assume your TwiML App handles what to do next.
            // You can also pass parameters to your TwiML app if needed.
            const params = {}; // e.g. { To: "client_or_number_to_call_via_twiml" }
            
            try {
                // This initiates an outbound call using the TwiML App specified in the VoiceGrant on the server
                await twilioDevice.connect({ params }); 
            } catch (error) {
                console.error("Call failed: ", error);
                appendMessageToChatLog(`[Call failed: ${error.message}]`, 'system');
                callStatusDiv.textContent = `Call Error: ${error.message}`;
                callAgentButton.disabled = false;
            }
        };
    }

    if (hangupButton) {
        hangupButton.onclick = () => {
            if (twilioDevice) {
                twilioDevice.disconnectAll(); // Disconnects the active call
            }
        };
    }

    // Initially disable buttons
    if(hangupButton) hangupButton.disabled = true;
    if(callAgentButton) callAgentButton.disabled = true; // Will be enabled once Twilio device is ready
    if(stopButton) stopButton.disabled = true; // Initially no recording

});