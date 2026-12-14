// Requests of CI jobs and people that wait for a check. One constant rate per start, the rates
// and the number of processes are set by loadtest/api.py.
import http from "k6/http";
import { check } from "k6";
import { SharedArray } from "k6/data";

const URL = __ENV.URL || "http://127.0.0.1:8000";
const skill = new SharedArray("skill", () => [
  open("../skills/reconcile-exports/SKILL.md"),
  open("../examples/broken-units/reconcile-exports/SKILL.md"),
]);
const json = { headers: { "Content-Type": "application/json" } };
const compare = JSON.stringify({
  old: Array(12).fill([1, 1, 1]),
  new: Array(4).fill([0, 0, 1]).concat(Array(8).fill([1, 1, 1])),
});

export const options = {
  scenarios: {
    load: {
      executor: "constant-arrival-rate",
      rate: Number(__ENV.RATE || 50),
      duration: __ENV.DURATION || "20s",
      preAllocatedVUs: 100,
      maxVUs: 400,
    },
  },
  summaryTrendStats: ["med", "p(95)", "p(99)", "max"],
};

// A finished check to read. The service must have at least one, loadtest/api.py makes it.
const ID = __ENV.CHECK_ID;

export default function () {
  const x = Math.random();
  let r;
  if (x < 0.8) {
    r = http.get(`${URL}/v1/checks/${ID}`, { tags: { kind: "status" } });
  } else if (x < 0.9) {
    r = http.get(`${URL}/v1/checks/${ID}/report`, { tags: { kind: "report" } });
  } else if (x < 0.95) {
    r = http.post(`${URL}/v1/compare`, compare, { ...json, tags: { kind: "compare" } });
  } else {
    const body = {
      skill: "reconcile-exports",
      old: { "SKILL.md": skill[0] },
      new: { "SKILL.md": skill[1] },
      label: `load ${__VU}-${__ITER}-${x}`,
    };
    r = http.post(`${URL}/v1/checks`, JSON.stringify(body), { ...json, tags: { kind: "submit" } });
  }
  check(r, { ok: (r) => r.status === 200 || r.status === 202 });
}
