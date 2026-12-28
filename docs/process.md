# Process

The goal was a solid 3D character who matches one photo, survives a change of light, and can later be driven by a face model. Each step had to pass a check before the next one started, because an error in the head shape or the light ends up baked into everything after it.

## 1. Head

GNM is a head model with adjustable identity and expression. We fit it to facial landmarks in the photo and in three pictures of the reference splat (front, 35° and profile). The photo alone cannot say how far the nose sticks out. The splat can.

A second fit then assumes the splat views are the same rigid head seen by a camera on a circle, which removes the slack left by fitting each view separately. A 60° view was kept out of the fit as a check.

![Photo, grey head and outline from five angles](images/head_fit.jpg)

## 2. Light

Light adds up, so a scene lit by three lamps equals the sum of three pictures with one lamp each. We render the plain head once under each of 285 lights (different directions, heights and sizes), then solve for the mix that reproduces the photo's shading.

The head wears one flat skin color here. If we used the photo as a texture, a wrong light could hide behind it. Rough blocks stand in for the hair so that its shadows fall in the right place.

The leftover shading error around the nose was then used to refine the nose shape, by at most 1.3 mm.

![Photo beside plain skin under the recovered light](images/light.jpg)

## 3. Skin

Dividing the light out of the photo gives skin color without shadows. Shine and pores become material settings, so highlights move when the light moves. The test is to move the lamp, or color it orange, and look for old shadows that stay put.

![Skin under the recovered light, a moved light and an orange light](images/skin.jpg)

The top row still has photo hair smeared on the scalp. Real hair covers it later.

## 4. Hair and body, first attempt

The first hair was grown to match the front of the photo, and the body was a simple tube shape. The front looked good. From above and behind it fell apart: only 37.5% of the strands started within 3 mm of the scalp, so the hair was a shell facing the camera, and the shoulders were a block.

**The lesson: judge from the top, the back and the sides, not mostly from the front.** `./foundry check` now renders six hard angles for this reason.

## 5. Hair and body, rebuilt

- **Body:** a MakeHuman body fitted to the head and to the shoulders in the photo, joined at the neck and dressed in a separate tank top.
- **Hair:** about 100,000 strands, every one rooted on the scalp, combed away from the parting and draped over the head and shoulders. About 66,000 more follow locks traced from the photo, so the front keeps its layers.
- **Color:** render, compare with the photo, correct the body paint, repeat.

![First version beside the rebuilt version](images/rebuild_before_now.jpg)

![The fitted, dressed body](images/body.jpg)

## 6. Real-time splat

We path trace 252 pictures (168 all around, 84 close to the face), and train a Gaussian splat on 234 of them. The other 18 measure quality. A last step cuts the bottom edge clean and removes oversized splats that caused a grey haze under the torso.

![Six hard angles of the path-traced model](images/angles.jpg)

## Not done

Blinking, expressions and talking. GNM can drive them, which is why the head uses it.
