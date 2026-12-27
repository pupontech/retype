export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.hostname === "autoswitch.uriv.me") {
      url.hostname = "retype.uriv.me";
      return Response.redirect(url.toString(), 301);
    }
    const res = await env.ASSETS.fetch(request);
    if (url.pathname === "/install.sh" && res.ok) {
      const headers = new Headers(res.headers);
      headers.set("Content-Type", "text/plain; charset=utf-8");
      return new Response(res.body, {
        status: res.status,
        statusText: res.statusText,
        headers,
      });
    }
    return res;
  },
};
