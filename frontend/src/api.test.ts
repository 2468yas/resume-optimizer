import { afterEach, describe, expect, it, vi } from "vitest";

import { addCustomSkill, removeCustomSkill } from "./api";

// fake fetch that records what got sent and answers with the given status + body
function mockFetch(status: number, body: unknown) {
  const fn = vi.fn(async () => new Response(body === null ? null : JSON.stringify(body), { status }));
  vi.stubGlobal("fetch", fn);
  return fn;
}

afterEach(() => vi.unstubAllGlobals());

describe("custom skill list", () => {
  it("posts the new skill as JSON", async () => {
    const fetch = mockFetch(201, { skill: "gdb", category: "systems", aliases: [] });
    const added = await addCustomSkill("gdb", "systems");
    expect(added.skill).toBe("gdb");
    const [url, init] = fetch.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toMatch(/\/skills\/custom$/);
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body as string)).toEqual({ skill: "gdb", category: "systems", aliases: [] });
  });

  it("shows the API's error when the skill is already known", async () => {
    mockFetch(409, { detail: '"Kafka" is already in the skill list (as Kafka)' });
    await expect(addCustomSkill("Kafka", "data")).rejects.toThrow("already in the skill list");
  });

  it("url-encodes names on delete and is fine with an empty 204", async () => {
    const fetch = mockFetch(204, null);
    await expect(removeCustomSkill("Cloud Pub/Sub")).resolves.toBeNull();
    const [url, init] = fetch.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toMatch(/\/skills\/custom\/Cloud%20Pub%2FSub$/);
    expect(init.method).toBe("DELETE");
  });
});
