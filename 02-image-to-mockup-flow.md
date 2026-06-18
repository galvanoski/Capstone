# Example: Image Upload → Mockup → SEO → Social Post

A user uploads a design and builds a full product listing end-to-end.

---

**User:** *[uploads a PNG logo — a cartoon cat wearing a hoodie in front of a server rack]*

**Assistant:**

> Image uploaded successfully. Here's what you can do next:
>
> 🪄 Create Image Prompt
> 👕 T-Shirt Mockup
> ☕ Mug Mockup
> 🏷️ Sticker Mockup
> 👕 Hoodie Mockup
> 🔍 SEO Metadata
> 📣 Create Social Media Post

---

**User:**
Create a hoodie mockup.

**Assistant:** *[streaming]*

> 🎨 Generating hoodie mockup with your design...

*[image appears: a black hoodie with the cat-in-front-of-server-rack design printed on the chest]*

> **Product:** Pullover Hoodie
> **Color:** Black
> **Print:** Front center chest
> **Size:** Adult unisex M–3XL
>
> Next steps:
> 🪄 Create Image Prompt
> 🔍 SEO Metadata
> 📣 Create Social Media Post

---

**User:**
Generate SEO metadata for this hoodie.

**Assistant:** *[streaming]*

The agent calls `_describe_image()` on the uploaded design, then generates SEO based on the actual visual content.

| Field | Value |
|---|---|
| **Title** | Geek Cat Hoodie — Server Rack Design for IT Engineers |
| **Description** | Cozy black pullover hoodie featuring a cartoon cat in front of a server rack. Perfect for datacenter visits, late-night deploys, and LAN parties. Heavyweight cotton-blend fleece. |
| **Keywords** | geek cat hoodie, server rack hoodie, IT engineer gift, programmer hoodie, datacenter clothing, tech apparel, developer sweatshirt |
| **URL Slug** | geek-cat-server-rack-hoodie |

---

**User:**
Create a social media post for this.

**Assistant:** *[streaming]*

**📣 Instagram / LinkedIn / Twitter Post**

**Headline:**
This cat runs on more than just catnip. 🐱☕️

**Body:**
Meet the newest member of the NOC team — ready for on-call duty in our Geek Cat Server Rack Hoodie. Built with:
- Heavyweight cotton-blend fleece (420gsm)
- A front pocket big enough for a laptop charger + snacks
- A design that says "I keep the packets flowing"

Whether you're swapping a failed drive or just pretending to read logs, this hoodie keeps you warm in the coldest server rooms.

👉 **Available now** in black, sizes M–3XL.

**Hashtags:**
#DevOpsFashion #ServerRoomStyle #ITLife #GeekCat #TechApparel

---

**Suggested Actions:**
- 🎨 Create Image Prompt
- 🔍 SEO Metadata
- 📣 Create Social Media Post
- 🔄 Regenerate
