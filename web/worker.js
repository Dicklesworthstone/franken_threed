// Runs before the static assets: one canonical host, and long caching for files named by their content.
// Everything under /assets/ carries a content hash in its name; media and scenes are versioned by query instead.
const HASHED = /^\/assets\/[^/]+$|^\/home\.[0-9a-f]{10}\.css$/;

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.hostname === "www.frankenthreed.com") {
      url.hostname = "frankenthreed.com";
      return Response.redirect(url.href, 308);
    }
    const response = await env.ASSETS.fetch(request);
    if (response.ok && HASHED.test(url.pathname)) {
      const cached = new Response(response.body, response);
      cached.headers.set("Cache-Control", "public, max-age=31536000, immutable");
      return cached;
    }
    return response;
  },
};
