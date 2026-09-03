const test = require("node:test");
const assert = require("node:assert/strict");
const {_helpers} = require("./index");

test("escapeHtml escapes HTML entities and handles non-string values", () => {
  const {escapeHtml} = _helpers;
  assert.equal(
      escapeHtml("<script>alert(\"XSS\")</script>"),
      "&lt;script&gt;alert(&quot;XSS&quot;)&lt;/script&gt;",
  );
  assert.equal(escapeHtml("Tom & Jerry's"), "Tom &amp; Jerry&#039;s");
  assert.equal(escapeHtml(null), "");
  assert.equal(escapeHtml(undefined), "");
  assert.equal(escapeHtml(12345), "12345");
});

test("isInvalidEmail correctly identifies valid and invalid emails", () => {
  const {isInvalidEmail} = _helpers;
  // Valid emails
  assert.equal(isInvalidEmail("user@example.com"), false);
  assert.equal(isInvalidEmail("first.last@sub.domain.org"), false);
  assert.equal(isInvalidEmail("user+tag@domain.co.uk"), false);

  // Invalid emails
  assert.equal(isInvalidEmail(""), true);
  assert.equal(isInvalidEmail("not-an-email"), true);
  assert.equal(isInvalidEmail("user@"), true);
  assert.equal(isInvalidEmail("@domain.com"), true);
  assert.equal(isInvalidEmail("user@domain"), true);
  assert.equal(isInvalidEmail(null), true);
  assert.equal(isInvalidEmail(undefined), true);
  assert.equal(isInvalidEmail(123), true);
});

test("extractClientIp extracts forwarded IP or falls back to req.ip", () => {
  const {extractClientIp} = _helpers;

  // Single forwarded IP
  assert.equal(
      extractClientIp({headers: {"x-forwarded-for": "203.0.113.195"}}),
      "203.0.113.195",
  );

  // Multiple comma-separated IPs (picks first client IP)
  assert.equal(
      extractClientIp({
        headers: {
          "x-forwarded-for": "203.0.113.195, 70.41.3.18, 150.172.238.178",
        },
      }),
      "203.0.113.195",
  );

  // Fallback to req.ip
  assert.equal(
      extractClientIp({headers: {}, ip: "198.51.100.1"}),
      "198.51.100.1",
  );

  // Fallback to empty string
  assert.equal(extractClientIp({headers: {}}), "");
});

test("source validation logic allows only bbc and g1, defaults to bbc", () => {
  const VALID_SOURCES = ["bbc", "g1"];
  const resolveSources = (sources) => {
    let subscriberSources = ["bbc"];
    if (Array.isArray(sources) && sources.length > 0) {
      subscriberSources = sources.filter((s) => VALID_SOURCES.includes(s));
      if (subscriberSources.length === 0) subscriberSources = ["bbc"];
    }
    return subscriberSources;
  };

  assert.deepEqual(resolveSources(["bbc"]), ["bbc"]);
  assert.deepEqual(resolveSources(["g1"]), ["g1"]);
  assert.deepEqual(resolveSources(["bbc", "g1"]), ["bbc", "g1"]);
  assert.deepEqual(resolveSources(["g1", "unknown"]), ["g1"]);
  assert.deepEqual(resolveSources(["invalid"]), ["bbc"]);
  assert.deepEqual(resolveSources([]), ["bbc"]);
  assert.deepEqual(resolveSources(null), ["bbc"]);
  assert.deepEqual(resolveSources(undefined), ["bbc"]);
});
