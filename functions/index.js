// functions/index.js
//
// Cloud Functions for the daily-bot subscription system.
// The welcome email uses the latest rendered HTML template stored in
// Firestore by the Python daily_bot package, so the template is
// maintained in a single place (src/daily_bot/templates/email.html.j2).

const functions = require("firebase-functions");
const admin = require("firebase-admin");
const cors = require("cors")({
  origin: [
    "https://thedailybot.web.app",
    "https://news-summary-3baaa.web.app",
  ],
});
const nodemailer = require("nodemailer");

// Enable after registering the production web app with Firebase App Check.
// Keeping rollout explicit prevents breaking the public form before its
// reCAPTCHA site key is configured.
const REQUIRE_APP_CHECK = process.env.REQUIRE_APP_CHECK === "true";

admin.initializeApp();
const db = admin.firestore();

const verifyAppCheck = async (req, res) => {
  if (!REQUIRE_APP_CHECK) return true;
  const token = req.header("X-Firebase-AppCheck");
  if (!token) {
    res.status(401).json({message: "App verification required."});
    return false;
  }
  try {
    await admin.appCheck().verifyToken(token);
    return true;
  } catch (error) {
    console.warn("Invalid App Check token:", error.message);
    res.status(401).json({message: "App verification failed."});
    return false;
  }
};

// ==========================================================
//  HTML ESCAPING (XSS protection for AI-generated content)
// ==========================================================
const escapeHtml = (str) => {
  if (str == null) return "";
  return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
};

// ==========================================================
//  EMAIL VALIDATION
// ==========================================================
const isInvalidEmail = (email) => {
  return typeof email !== "string" || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email);
};

// ==========================================================
//  IP GEOLOCATION (HTTPS country lookup, no API key)
// ==========================================================
//
// The country code is only used to distinguish Brazilian from global
// subscribers. This is best-effort telemetry and never blocks signup.

const extractClientIp = (req) => {
  // Firebase Functions runs behind a load balancer that forwards the
  // original client IP in x-forwarded-for as a comma-separated list.
  const xff = req.headers["x-forwarded-for"];
  if (typeof xff === "string" && xff.length > 0) {
    return xff.split(",")[0].trim();
  }
  return req.ip || "";
};

const geolocateIp = async (ip) => {
  if (!ip || ip === "::1" || ip === "127.0.0.1") return null;
  try {
    const response = await fetch(
        `https://ipapi.co/${encodeURIComponent(ip)}/country/`,
        {signal: AbortSignal.timeout(3000)},
    );
    if (!response.ok) return null;
    const country = (await response.text()).trim().toUpperCase();
    return country ? {country, city: null, timezone: null, lat: null, lon: null} : null;
  } catch (err) {
    console.warn("Country lookup failed:", err.message);
    return null;
  }
};

// ==========================================================
//  WELCOME EMAIL — fetch template from Firestore
// ==========================================================
const sendWelcomeEmail = async (recipientEmail) => {
  const senderEmail = process.env.SENDER_EMAIL;
  const senderPass = process.env.SENDER_PASSWORD;

  if (!senderEmail || !senderPass) {
    console.warn("Skipping welcome email: missing SENDER_EMAIL or SENDER_PASSWORD.");
    return;
  }

  const templateSnap = await db.collection("emailTemplates").doc("latest").get();
  if (!templateSnap.exists) {
    console.warn("No email template in Firestore; skipping welcome email.");
    return;
  }

  const htmlBody = (templateSnap.data() || {}).html;
  if (!htmlBody) {
    console.warn("Empty template in Firestore; skipping welcome email.");
    return;
  }

  const transporter = nodemailer.createTransport({
    service: "gmail",
    auth: {user: senderEmail, pass: senderPass},
  });

  await transporter.sendMail({
    from: `"The Daily Bot" <${senderEmail}>`,
    to: recipientEmail,
    subject: "\u2728 Welcome! Here is today's briefing",
    html: htmlBody,
  });
  console.log(`Welcome email sent to ${recipientEmail}`);
};

// ==========================================================
//  FUNCTION 1: ADD SUBSCRIBER + SEND WELCOME EMAIL
// ==========================================================
exports.addSubscriber = functions.https.onRequest((req, res) => {
  cors(req, res, async () => {
    if (!(await verifyAppCheck(req, res))) return;
    if (req.method !== "POST") {
      return res.status(405).json({message: "Method Not Allowed"});
    }

    const {email, sources, timezone} = req.body;
    if (!email || isInvalidEmail(email)) {
      return res.status(400).json({message: "Please provide a valid email."});
    }
    const normalizedEmail = String(email).trim().toLowerCase();

    const VALID_SOURCES = ["bbc", "g1"];
    let subscriberSources = ["bbc"];
    if (Array.isArray(sources) && sources.length > 0) {
      subscriberSources = sources.filter((s) => VALID_SOURCES.includes(s));
      if (subscriberSources.length === 0) subscriberSources = ["bbc"];
    }

    // browser_timezone is the IANA zone reported by the client JS
    // (e.g. "America/Sao_Paulo"). It's separate from the IP-based
    // timezone stored below so we can compare the two and prefer the
    // browser value when reasoning about the user's actual locale.
    const browserTimezone =
      typeof timezone === "string" && timezone.length > 0 && timezone.length <= 128 ? timezone : null;

    try {
      const subscribersRef = db.collection("subscribers");

      // Best-effort IP geolocation; never block the signup on it.
      const clientIp = extractClientIp(req);
      const geo = await geolocateIp(clientIp);

      const doc = {
        email: normalizedEmail,
        sources: subscriberSources,
        subscribedAt: admin.firestore.FieldValue.serverTimestamp(),
        country: geo ? geo.country : null,
        city: geo ? geo.city : null,
        timezone: geo ? geo.timezone : null,
        browser_timezone: browserTimezone,
        lat: geo ? geo.lat : null,
        lon: geo ? geo.lon : null,
      };
      try {
        await subscribersRef.doc(normalizedEmail).create(doc);
      } catch (createError) {
        if (createError.code === 6 || createError.code === "already-exists") {
          return res.status(409).json({message: "This email is already subscribed."});
        }
        throw createError;
      }

      try {
        await sendWelcomeEmail(normalizedEmail);
      } catch (emailError) {
        console.error("Failed to send welcome email:", emailError);
      }

      return res.status(201).json({message: "Subscription successful! Check your inbox."});
    } catch (error) {
      console.error("Error adding subscriber:", error);
      return res.status(500).json({message: "Something went wrong. Please try again."});
    }
  });
});

// ==========================================================
//  FUNCTION 2: LATEST NEWS API
// ==========================================================
exports.latestNews = functions.https.onRequest((req, res) => {
  cors(req, res, async () => {
    try {
      const snapshot = await db.collection("dailySummaries").orderBy("date", "desc").limit(1).get();
      if (snapshot.empty) return res.status(404).json({error: "No news summaries found"});

      const data = snapshot.docs[0].data();
      const articles = (data.articles || []).map((a) => ({
        title: escapeHtml(a.title),
        summary: escapeHtml(a.summary),
        url: escapeHtml(a.url),
        image_url: escapeHtml(a.image_url),
        category: escapeHtml(a.category),
        source: escapeHtml(a.source || "bbc"),
      }));

      return res.status(200).json({date: data.date, articles});
    } catch (err) {
      console.error(err);
      return res.status(500).json({error: "Server error"});
    }
  });
});

// ==========================================================
//  FUNCTION 3: UNSUBSCRIBE API
// ==========================================================
exports.unsubscribeUser = functions.https.onRequest((req, res) => {
  cors(req, res, async () => {
    if (!(await verifyAppCheck(req, res))) return;
    if (req.method !== "POST") return res.status(405).json({message: "Method not allowed"});
    const {email} = req.body;
    if (!email || isInvalidEmail(email)) return res.status(400).json({message: "Invalid email"});
    const normalizedEmail = String(email).trim().toLowerCase();

    try {
      const ref = db.collection("subscribers");
      const directRef = ref.doc(normalizedEmail);
      const directDoc = await directRef.get();
      const docs = directDoc.exists ? {
        empty: false,
        forEach: (fn) => fn(directDoc),
      } : await ref.where("email", "==", normalizedEmail).get();
      if (docs.empty) return res.status(404).json({message: "Email not found"});

      const batch = db.batch();
      docs.forEach((d) => batch.delete(d.ref));
      await batch.commit();

      return res.status(200).json({message: "Unsubscribed successfully"});
    } catch (err) {
      console.error(err);
      return res.status(500).json({message: "Server error"});
    }
  });
});

exports._helpers = {
  escapeHtml,
  isInvalidEmail,
  extractClientIp,
};
