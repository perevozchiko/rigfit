#include <doctest/doctest.h>

#include "json.h"

using namespace rigfit;

TEST_CASE("json round trip") {
    json::Value o = json::Value::object();
    o.set("b", 1);
    o.set("a", "x\"y\n\u00e9");
    json::Value arr = json::Value::array();
    arr.push(true);
    arr.push(nullptr);
    arr.push(2.5);
    o.set("arr", arr);
    std::string s = o.dump();
    CHECK(s.find("\"b\"") < s.find("\"a\""));  // insertion order kept
    auto back = json::parse(s);
    REQUIRE(back);
    CHECK((*back)["b"].as_number() == 1);
    CHECK((*back)["a"].as_string() == "x\"y\n\u00e9");
    CHECK((*back)["arr"].elements().size() == 3);
    CHECK((*back)["missing"]["deeper"].is_null());
}

TEST_CASE("json parser rejects bad input") {
    std::string err;
    CHECK_FALSE(json::parse("{", &err));
    CHECK_FALSE(json::parse("[1,]"));
    CHECK_FALSE(json::parse("{\"a\":1} x"));
    CHECK_FALSE(json::parse(std::string(200, '[') + std::string(200, ']')));  // too deep
    CHECK(json::parse("\"\\ud83d\\ude00\"")->as_string() == "\xF0\x9F\x98\x80");
    CHECK(json::parse(" [1e3, -0.5, 0] ")->elements()[0].as_number() == 1000);
}
