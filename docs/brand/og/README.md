# Link-preview card (og:image)

`../png/og-card-1200x627.png` is the Open Graph image that LinkedIn, Slack and X show for
xungirl.com/echostream/ and /echostream/demo/ (served from the blog at /echostream/og.png).

Rebuild: copy `../svg/lockup-horizontal-on-dark.svg` here as `logo.svg`, put a 1440-wide
2x screenshot of the demo as `shot.png` (viewer "Anime & comics · Good looks", Like, Skip, Like),
then `node render.mjs "$PWD/card.html" "$PWD/og@2x.png"` and
`sips -z 627 1200 og@2x.png --out ../png/og-card-1200x627.png`.
The screenshot fades out after card 2 on purpose: the titles are real KuaiRec captions and
some of the ones below are crime news, which should not be on a preview card.
