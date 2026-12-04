const KEY = "moderation-key";

export const apiKey = {
  get: () => sessionStorage.getItem(KEY) ?? "",
  set: (key: string) => sessionStorage.setItem(KEY, key.trim()),
};

export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

/** Calls the moderation service; errors carry the service's own message. */
export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const key = apiKey.get();
  const response = await fetch(path, {
    ...init,
    headers: { "Content-Type": "application/json", ...(key ? { Authorization: `Bearer ${key}` } : {}) },
  });
  if (!response.ok) {
    if (response.status === 401) throw new ApiError("Wrong or missing API key", 401);
    const body = await response.json().catch(() => null);
    const detail = body?.detail;
    const message = typeof detail === "string" ? detail : Array.isArray(detail) ? detail.map((d) => d.msg).join("; ") : `HTTP ${response.status}`;
    throw new ApiError(message, response.status);
  }
  return response.json() as Promise<T>;
}

export const json = (body: unknown): RequestInit => ({ body: JSON.stringify(body) });
