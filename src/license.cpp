// SPDX-License-Identifier: LicenseRef-rigfit-commercial
#include "license.h"

#include <cstdint>
#include <cstdio>
#include <ctime>
#include <filesystem>

#include "json.h"
#include "sys.h"

#ifndef RIGFIT_GUMROAD_PRODUCT_ID
#define RIGFIT_GUMROAD_PRODUCT_ID ""
#endif
#ifndef RIGFIT_BUY_URL
#define RIGFIT_BUY_URL ""
#endif

namespace rigfit {

namespace fs = std::filesystem;

namespace {

constexpr int kMaxActivations = 10;

std::string license_path() { return (fs::path(sys::config_dir()) / "license.json").string(); }

// Keyed FNV-1a over the stored fields. It only stops casual edits of the
// file; a determined user can always patch a local binary.
std::string seal(const std::string& key, const std::string& product) {
    std::uint64_t h = 1469598103934665603ull;
    const std::string s = std::string("rigfit/2026/") + product + "/" + key + "/pro";
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    char buf[20];
    std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(h));
    return buf;
}

std::string hint(const std::string& key) {
    return key.size() > 4 ? key.substr(key.size() - 4) : key;
}

}  // namespace

const char* gumroad_product_id() { return RIGFIT_GUMROAD_PRODUCT_ID; }
const char* buy_url() { return RIGFIT_BUY_URL; }

LicenseState parse_gumroad_reply(const std::string& body, const std::string& key) {
    LicenseState s;
    std::string err;
    auto doc = json::parse(body, &err);
    if (!doc || !doc->is_object()) {
        s.message = "unexpected reply from Gumroad";
        return s;
    }
    if (!(*doc)["success"].as_bool()) {
        s.message = (*doc)["message"].as_string().empty() ? "Gumroad did not accept this key"
                                                          : (*doc)["message"].as_string();
        return s;
    }
    const auto& p = (*doc)["purchase"];
    if (p["refunded"].as_bool() || p["chargebacked"].as_bool() || p["disputed"].as_bool()) {
        s.message = "this purchase was refunded or disputed";
        return s;
    }
    if ((*doc)["uses"].as_number() > kMaxActivations) {
        s.message = "this key has been activated on more than " + std::to_string(kMaxActivations) +
                    " machines; write to the seller if you need more";
        return s;
    }
    s.pro = true;
    s.email = p["email"].as_string();
    s.key_hint = hint(key);
    s.message = "Pro activated";
    return s;
}

LicenseState license_state() {
    LicenseState s;
#ifdef RIGFIT_UNLOCK_ALL
    s.pro = true;
    s.message = "development build, everything unlocked";
    return s;
#else
    auto text = sys::read_text(license_path());
    if (!text) return s;
    auto doc = json::parse(*text);
    if (!doc) return s;
    const std::string key = (*doc)["key"].as_string();
    const std::string product = (*doc)["product"].as_string();
    if (key.empty() || (*doc)["seal"].as_string() != seal(key, product)) {
        s.message = "stored license is damaged; run rigfit activate again";
        return s;
    }
    s.pro = true;
    s.key_hint = hint(key);
    s.email = (*doc)["email"].as_string();
    return s;
#endif
}

LicenseState activate_license(const std::string& key) {
    LicenseState s;
    const std::string product = gumroad_product_id();
    if (product.empty()) {
        s.message = "this build has no product id; download rigfit from the product page";
        return s;
    }
    if (key.size() < 8 || key.size() > 128) {
        s.message = "that does not look like a license key";
        return s;
    }
    auto curl = sys::which("curl");
    if (!curl) {
        s.message = "curl is needed to check the key once; install curl and try again";
        return s;
    }
    const sys::ProcResult r = sys::run({*curl, "-sS", "--max-time", "20", "-X", "POST",
                                        "https://api.gumroad.com/v2/licenses/verify",
                                        "--data-urlencode", "product_id=" + product,
                                        "--data-urlencode", "license_key=" + key,
                                        "-d", "increment_uses_count=true"});
    if (!r.started || r.out.empty()) {
        s.message = "could not reach Gumroad; check the internet connection and try again";
        return s;
    }
    s = parse_gumroad_reply(r.out, key);
    if (!s.pro) return s;

    json::Value doc = json::Value::object();
    doc.set("key", key);
    doc.set("product", product);
    doc.set("email", s.email);
    doc.set("activated_at", static_cast<long long>(std::time(nullptr)));
    doc.set("seal", seal(key, product));
    if (!sys::write_text(license_path(), doc.dump())) {
        s.pro = false;
        s.message = "key is valid but could not be saved to " + license_path();
    }
    return s;
}

bool deactivate_license() {
    std::error_code ec;
    return fs::remove(license_path(), ec);
}

}  // namespace rigfit
