// --- DOM ELEMENT GETTERS (Declare all at the top) ---
const audioPlayback = document.getElementById('audioPlayback');
const statusDiv = document.getElementById('status');
const audioFileInput = document.getElementById('audioFileInput');
const uploadButton = document.getElementById('uploadButton');
const scrollToTopBtn = document.getElementById('scrollToTopBtn');
const callAgentButton = document.getElementById('callAgentButton');
const hangupButton = document.getElementById('hangupButton');
const callStatusDiv = document.getElementById('callStatus');
const nameInput = document.getElementById('nameInput');
const chatLog = document.getElementById('log'); // Ensure this ID ('log' or 'chatLog') matches your HTML
const recordButton = document.getElementById('recordButton');
const stopButton = document.getElementById('stopButton');
const responseTextDiv = document.getElementById('responseText');
const responseAudio = document.getElementById('responseAudio');
// const startButton = document.getElementById('startButton'); // Uncomment if you use a startButton

// --- GLOBAL VARIABLES ---
let mediaRecorder;
let audioChunks = [];
let lastInputMethod = null; // Can be 'record', 'upload', or 'call'
let twilioDevice;
let activeConnection;
let webSocket; // If used for other purposes, otherwise can be removed if only for PCM
let audioContext; // For PCM player if you implement it
let pcmPlayer; // For PCM player if you implement it

// --- CORE FUNCTIONS ---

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
    messageDiv.appendChild(timestampSpan);
    if (chatLog) {
        chatLog.appendChild(messageDiv);
        // chatLog.scrollTop = chatLog.scrollHeight; // Optional: if chatLog has its own scroll
    }
    window.scrollTo(0, document.body.scrollHeight); // Scroll main window
}

async function sendAudioDataToServer(audioData, fileName) {
    if (statusDiv) statusDiv.textContent = 'Sending audio to server...';
    appendMessageToChatLog("[Sending audio for transcription...]", 'user');
    const formData = new FormData();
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
        if (statusDiv) statusDiv.textContent = 'Transcription received. Understanding intent...';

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
        if (statusDiv) statusDiv.textContent = 'Intent understood. Generating reply...';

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
        if (statusDiv) statusDiv.textContent = 'Reply received. Generating audio...';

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
        if (audioPlayback) {
            audioPlayback.src = ttsAudioUrl;
            audioPlayback.play();
        }
        if (statusDiv) statusDiv.textContent = 'Agent response playing.';

        if (audioPlayback) {
            audioPlayback.onended = () => {
                if (statusDiv) statusDiv.textContent = 'Agent finished. Ready for your next input.';
                if (lastInputMethod === 'record') {
                    if (recordButton && !recordButton.disabled) {
                        appendMessageToChatLog('[Auto-restarting recording...]', 'system');
                        recordButton.click();
                    }
                } else if (lastInputMethod === 'upload') {
                    appendMessageToChatLog('[Please select a new file to upload.]', 'system');
                    if (statusDiv) statusDiv.textContent = 'Please select a new audio file to continue.';
                    if (audioFileInput) audioFileInput.value = '';
                    if (uploadButton) uploadButton.disabled = false;
                }
            };
        }

    } catch (error) {
        console.error('Error in processing chain:', error);
        if (statusDiv) statusDiv.textContent = `Error: ${error.message}`;
        appendMessageToChatLog(`Error: ${error.message}`, 'system');
        if (recordButton) recordButton.disabled = false;
        if (stopButton) stopButton.disabled = true;
        if (uploadButton) uploadButton.disabled = false;
    }
}

async function initializeTwilioDevice() {
    appendMessageToChatLog('[Initializing Twilio Device...]', 'system');
    if (callStatusDiv) callStatusDiv.textContent = 'Initializing...';
    try {
        const response = await fetch('http://127.0.0.1:8000/token', { method: 'POST' });
        if (!response.ok) {
            const errorData = await response.json().catch(() => ({ detail: response.statusText }));
            throw new Error(`Failed to get Twilio token: ${errorData.detail || response.statusText}`);
        }
        const data = await response.json();
        const token = data.token;

        twilioDevice = new Twilio.Device(token, {
            logLevel: 1,
        });

        twilioDevice.on("ready", function(device) {
            appendMessageToChatLog('[Twilio Device Ready]', 'system');
            if (callStatusDiv) callStatusDiv.textContent = 'Ready to call';
            if (callAgentButton) callAgentButton.disabled = false;
        });

        twilioDevice.on("error", function(error) {
            console.error("Twilio.Device Error: ", error);
            appendMessageToChatLog(`[Twilio Error: ${error.message}]`, 'system');
            if (callStatusDiv) callStatusDiv.textContent = `Error: ${error.message}`;
            if (callAgentButton) callAgentButton.disabled = true;
        });

        twilioDevice.on("connect", function(connection) {
            activeConnection = connection;
            appendMessageToChatLog('[Call Connected]', 'system');
            if (callStatusDiv) callStatusDiv.textContent = 'Call Connected';
            if (callAgentButton) callAgentButton.disabled = true;
            if (hangupButton) hangupButton.disabled = false;
        });

        twilioDevice.on("disconnect", function(connection) {
            activeConnection = null;
            appendMessageToChatLog('[Call Disconnected]', 'system');
            if (callStatusDiv) callStatusDiv.textContent = 'Call Disconnected. Ready for new call.';
            if (callAgentButton) callAgentButton.disabled = false;
            if (hangupButton) hangupButton.disabled = true;
        });

        twilioDevice.register();

    } catch (error) {
        console.error('Error initializing Twilio Device:', error);
        appendMessageToChatLog(`[Error initializing Twilio: ${error.message}]`, 'system');
        if (callStatusDiv) callStatusDiv.textContent = `Initialization Error: ${error.message}`;
        if (callAgentButton) callAgentButton.disabled = true;
    }
}

// --- SCRIPT INITIALIZATION (DOM Ready) ---
document.addEventListener('DOMContentLoaded', () => {
    const callButton = document.getElementById('callButton');
    const hangupButton = document.getElementById('hangupButton');
    const callAgentButton = document.getElementById('callAgentButton'); // This might be an old reference or a different button
    const stopButton = document.getElementById('stopButton');
    const nameInput = document.getElementById('nameInput');

    if (callButton) {
        callButton.addEventListener('click', makeCall);
    }

    // Initialize Twilio Device
    initializeTwilioDevice();

    // Initially disable buttons that should be enabled by other actions
    if (hangupButton) hangupButton.disabled = true;
    if (callAgentButton) callAgentButton.disabled = true; // Enabled once Twilio is ready
    if (stopButton) stopButton.disabled = true; // Enabled when recording starts
});

// Function to update the call status display on the page
function updateCallStatus(status) {
    const callStatusElement = document.getElementById('callStatus');
    if (callStatusElement) {
        callStatusElement.textContent = `Call Status: ${status}`;
    } else {
        console.error('callStatus element not found in the DOM');
    }
}

async function makeCall() {
    console.log('makeCall function initiated');
    updateCallStatus('Calling...');

    if (!twilioDevice) {
        appendMessageToChatLog('[Twilio Device not initialized yet. Please wait.]', 'system');
        updateCallStatus('Error: Twilio not ready');
        console.error('Twilio Device not available to make a call.');
        return;
    }

    // Optional: You might want to pass parameters to your backend TwiML app
    // For example, the number to call or client identity if not handled by the token server
    const params = {}; // Add any parameters Twilio Voice `connect` might need, e.g., { To: 'client_name_or_number' }

    try {
        appendMessageToChatLog('[Attempting to connect call...]', 'system');
        activeConnection = await twilioDevice.connect({ params }); // Use the global activeConnection
        // Event handlers in initializeTwilioDevice (e.g., "connect", "disconnect") will manage UI updates from here.
    } catch (error) {
        console.error('Error making call:', error);
        appendMessageToChatLog(`[Call Error: ${error.message}]`, 'system');
        updateCallStatus(`Call Error: ${error.message}`);
        if (callAgentButton) callAgentButton.disabled = false; // Re-enable call button on failure
        if (hangupButton) hangupButton.disabled = true;
    }
}