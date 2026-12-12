// SPDX-License-Identifier: LicenseRef-rigfit-commercial
#pragma once

#include <string>

namespace rigfit {

struct LicenseState {
    bool pro = false;
    std::string key_hint;   // last 4 characters of the key
    std::string email;
    std::string message;
};

// Pro is unlocked by a Gumroad license key, checked once online and then
// stored in the config folder; rigfit works offline after that.
LicenseState license_state();

// Verifies `key` with Gumroad and stores it. Needs network and `curl`.
LicenseState activate_license(const std::string& key);

// Removes the stored key.
bool deactivate_license();

// Gumroad product id / buy link baked in at build time (may be empty).
const char* gumroad_product_id();
const char* buy_url();

// For tests: parse Gumroad's verify reply.
LicenseState parse_gumroad_reply(const std::string& body, const std::string& key);

}  // namespace rigfit
